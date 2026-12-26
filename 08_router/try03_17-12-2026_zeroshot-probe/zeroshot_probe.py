"""try03 -- the chemistry arm's answer-free router feature, and whether it works.

THE GATE (ROUTER_PIPELINE.md §9 step 3). If this fails, TxGemma-predict has no
prospective router feature at all, and that is a reportable finding rather than a
setback.

WHAT IS BEING REPLACED
  01/README §12's triage rule is the best predictor the chemistry arm has:

      "Run zero-shot first. It costs one hour, no training."
      1. zero-shot < 20th percentile -> do not fine-tune. Ship the base model.
      2. zero-shot > 45th and n_train > ~1,000 -> fine-tune. Expect ~20th percentile.

  Its input is the enrichment percentile OF THE REFERENCE DRUG among decoys, and
  r(zero-shot percentile, improvement) = +0.867. But a router faces a disease whose
  drug is unknown, so that percentile does not exist. The rule as written cannot be
  run prospectively.

THE SUBSTITUTION
  The rule's real content is "can the base model already separate true binders for
  this target from the field?" That is answerable with ANY known binder. Known actives
  are legitimate prior knowledge for a disease whose approved drug is unknown -- they
  come from ChEMBL/BindingDB measurements against the protein, not from the clinic.

  F9  zs_probe_enrichment
      Hold out PROBE_N of the target's known actives, score them against the frozen
      1,933-drug pool with the BASE model, and take their median percentile.
      The approved drug is never involved: `train_blind.jsonl` was built without it.

      Probes are ranked among POOL + PROBES rather than among the pool alone, so the
      measurement does not depend on whether an active happens to be an approved drug.

  F8  zs_pool_spread
      sd and distinct-value count of digit_exp over the pool. Needs no actives at all.
      Rationale: 01/try10 and try14 showed the failure mode is output degeneracy -- on
      cel, greedy emitted 54-57 distinct values across 500 decoys (~89% collapse). A
      target the model cannot resolve cannot be ranked, whatever the answer is.

  Probe selection is seeded and stratified by label decile, so a target is not judged
  on an unrepresentative potency slice.

THE TEST
  Does F9 track the reference-drug enrichment it replaces? The answer-dependent values
  already exist in O/zero_shot_8target/ and O/try16_equalized_pool/, so this is a
  direct comparison. n = 6 evaluable targets, which is small; report Spearman and the
  full per-target table, and do not over-read it.

READOUT. digit_exp only. LOWER = more potent = better (TDC normalized affinity, 0-1000).
01/try10: greedy returns the modal output rather than an estimate, and 01/README says
to report digit_exp. Greedy is recorded for the tie diagnostic and nothing else.

Base model, no LoRA: `score_pool_adapters.py` hard-requires adapters, so this is new
code reusing that script's primitives verbatim via the snapshotted pool_common.
"""

import json
import os
import random
import re
import statistics
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import pool_common as pc

MODEL = "google/txgemma-9b-predict"
# Targets whose reference drug is in pool_v1. gaucher (ambroxol) and nsiad (tolvaptan)
# are absent from the pool, so they have no answer-dependent number to validate against.
TARGETS = ["cf", "fabry", "attr", "cel", "mastocytosis", "tyrosinemia"]
PROBE_N = 40
SEED = 17
# Batch size for score_batch. 16 is conservative for a 9B model in bf16 on an 40G
# A100 at these prompt lengths (PDGFRA ~780 tokens). Raise only after watching memory.
BATCH_SIZE = 16
# Verification sample. 120 (not 24) so the rank-stability check has resolution: a
# displacement bound is meaningless on a handful of molecules. Costs ~2 min unbatched.
VERIFY_N = 120
MAX_REL_DRIFT = 0.02       # bf16 bound on digit_exp; observed 0.46% at batch 16
MIN_RANK_RHO = 0.999       # ordering is what every downstream number depends on
MAX_RANK_SHIFT_FRAC = 0.05 # max single-molecule rank displacement, as a fraction of n
ZS8 = os.path.join(pc.ORPHAN, "zero_shot_8target")


def digit_token_map(tok):
    m = {}
    for d in range(10):
        ids = tok(str(d), add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            return None
        m[d] = ids[0]
    return m


@torch.no_grad()
def score_both(model, tok, prompt, dmap):
    """Verbatim from 01/try16 score_pool_adapters.py -- greedy integer plus the
    digit-logit expectation. Width comes from the greedy output; a fixed width of 3
    was the try10 bug.

    Kept as the REFERENCE IMPLEMENTATION. score_batch must reproduce it exactly; the
    --verify mode asserts that. Do not delete it.
    """
    ids = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**ids, max_new_tokens=8, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    plen = ids["input_ids"].shape[1]
    text = tok.decode(out.sequences[0][plen:], skip_special_tokens=True).strip()
    try:
        greedy = int(text)
    except (ValueError, TypeError):
        greedy = None
    digit_exp = None
    if dmap is not None and greedy is not None and out.scores:
        width = max(1, min(4, len(str(greedy))))
        if len(out.scores) >= width:
            did = torch.tensor([dmap[d] for d in range(10)], device=out.scores[0].device)
            total, place = 0.0, 10 ** (width - 1)
            for pos in range(width):
                probs = torch.softmax(out.scores[pos][0][did].float(), dim=-1)
                total += float(sum(p * d for d, p in enumerate(probs.tolist()))) * place
                place //= 10
            digit_exp = total
    return greedy, digit_exp


@torch.no_grad()
def score_batch(model, tok, prompts, dmap, batch_size=BATCH_SIZE):
    """Batched equivalent of score_both. Returns [(greedy, digit_exp)] in input order.

    WHY THIS EXISTS. Nothing in this project batches: 01/try16 measured ~0.4-0.65 s per
    molecule at batch size 1. The router's labelling step is 364 targets x 1,933 drugs
    ~= 704k generations, which is ~98 GPU-h unbatched and ~15-20 batched. This is the
    single largest GPU line in the router plan.

    LEFT PADDING IS MANDATORY. These are decoder-only causal LMs: with right padding,
    generation continues from pad tokens and the first generated position is not the
    first answer token, so every digit lands in the wrong place value. `tok.padding_side
    = "left"` is set here rather than globally so the reference path is unaffected.

    The per-sequence width is taken from that sequence's own greedy output, exactly as
    in score_both -- NOT from a batch-wide maximum, which would silently reintroduce
    the try10 fixed-width bug for every short answer in the batch.

    out.scores[pos] is [batch, vocab], so column i of every position belongs to
    sequence i. Padding affects the prompt only, never the generated positions.
    """
    old_side = tok.padding_side
    tok.padding_side = "left"
    results = []
    try:
        did = None
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
            out = model.generate(**enc, max_new_tokens=8, do_sample=False,
                                 output_scores=True, return_dict_in_generate=True)
            plen = enc["input_ids"].shape[1]
            if did is None and dmap is not None and out.scores:
                did = torch.tensor([dmap[d] for d in range(10)],
                                   device=out.scores[0].device)
            for i in range(len(chunk)):
                text = tok.decode(out.sequences[i][plen:],
                                  skip_special_tokens=True).strip()
                try:
                    greedy = int(text)
                except (ValueError, TypeError):
                    greedy = None
                digit_exp = None
                if did is not None and greedy is not None and out.scores:
                    width = max(1, min(4, len(str(greedy))))
                    if len(out.scores) >= width:
                        total, place = 0.0, 10 ** (width - 1)
                        for pos in range(width):
                            probs = torch.softmax(
                                out.scores[pos][i][did].float(), dim=-1)
                            total += float(sum(p * d for d, p
                                               in enumerate(probs.tolist()))) * place
                            place //= 10
                        digit_exp = total
                results.append((greedy, digit_exp))
    finally:
        tok.padding_side = old_side
    return results


def verify_batching(model, tok, dmap, prompts,
                    rel_tol=MAX_REL_DRIFT, min_rho=MIN_RANK_RHO,
                    max_shift_frac=MAX_RANK_SHIFT_FRAC):
    """Gate the run on batched scoring being EQUIVALENT to the reference path.

    HISTORY -- job 25421169 failed here, and the failure was informative.
    The first version demanded |digit_exp_batched - digit_exp_ref| < 1e-3. All 24
    molecules "failed", but the GREEDY INTEGERS MATCHED EXACTLY on every one
    (436, 402, 525, 436, 545, ...). That is the diagnostic that matters: if left
    padding or position handling were wrong, the generated tokens themselves would
    differ, wildly. They did not. Only digit_exp drifted, by at most 2.2 on a value of
    ~470 (0.46%).

    The cause is bf16, not a bug: batching changes matmul reduction order and kernel
    selection, so logits differ in the last bits. A 1e-3 ABSOLUTE tolerance on a
    ~470-magnitude value is ~2e-6 relative, which is far below bf16's ~3 decimal
    digits. The tolerance was wrong, not the code.

    WHAT IS CHECKED NOW, in the order that matters:
      1. greedy integers identical -- hard fail. This is the padding/position check.
      2. digit_exp relative drift within rel_tol -- a sanity bound, not the criterion.
      3. RANK STABILITY -- the real criterion. Every number downstream is a rank or a
         percentile in a 1,933-drug field, so what must be stable is the ordering, not
         the float. Spearman >= min_rho and max rank displacement <= max_shift_frac of
         the sample.

    For scale: 01/try17 measured within-arm SEED spreads of 35-55 percentile points.
    A rank perturbation of a few places in 1,933 is ~0.1 percentile -- two orders of
    magnitude below noise this project has already documented and accepted. But it is
    measured here rather than assumed.
    """
    ref = [score_both(model, tok, p, dmap) for p in prompts]
    bat = score_batch(model, tok, prompts, dmap)

    # 1. greedy must be identical -- the padding check
    gbad = [(i, a[0], b[0]) for i, (a, b) in enumerate(zip(ref, bat)) if a[0] != b[0]]
    print(f"  [1] greedy identical: {len(prompts) - len(gbad)}/{len(prompts)}",
          flush=True)
    if gbad:
        for i, g1, g2 in gbad[:5]:
            print(f"      idx={i} ref={g1} batch={g2}", flush=True)
        print("FATAL: greedy output differs -- this is a padding/position bug, "
              "not numerical drift.")
        sys.exit(4)

    pairs = [(a[1], b[1]) for a, b in zip(ref, bat)
             if a[1] is not None and b[1] is not None]
    if len(pairs) < len(prompts):
        print(f"FATAL: {len(prompts) - len(pairs)} molecules produced no digit_exp.")
        sys.exit(4)

    # 2. relative drift
    rels = [abs(x - y) / max(1e-9, abs(x)) for x, y in pairs]
    maxrel = max(rels)
    print(f"  [2] digit_exp drift: max {maxrel*100:.3f}%, "
          f"median {sorted(rels)[len(rels)//2]*100:.3f}%  (bound {rel_tol*100:.1f}%)",
          flush=True)
    if maxrel > rel_tol:
        print("FATAL: digit_exp drift exceeds the bf16 bound -- not numerical noise.")
        sys.exit(4)

    # 3. rank stability -- the criterion that actually protects the results
    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0] * len(vals)
        for pos, i in enumerate(order):
            r[i] = pos + 1
        return r

    ra, rb = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    n = len(ra)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((a - ma) * (b - mb) for a, b in zip(ra, rb))
    den = (sum((a - ma) ** 2 for a in ra) * sum((b - mb) ** 2 for b in rb)) ** 0.5
    rho = num / den if den else float("nan")
    shift = max(abs(a - b) for a, b in zip(ra, rb))
    allowed = max(1, int(round(max_shift_frac * n)))
    print(f"  [3] rank stability over {n}: Spearman {rho:.6f} (bound {min_rho}), "
          f"max displacement {shift} (bound {allowed})", flush=True)
    if rho < min_rho or shift > allowed:
        print("FATAL: batching perturbs the ranking beyond the agreed bound.")
        sys.exit(4)
    print("  batching verified: ordering preserved.", flush=True)


def prompt_for(template, smiles):
    new, n = re.subn(r"(Drug SMILES: ).+", lambda m: m.group(1) + smiles,
                     template, count=1)
    if n != 1:
        raise RuntimeError("prompt template has no 'Drug SMILES:' line")
    return new


def pick_probes(actives, ref_smiles, n, seed):
    """n actives, stratified across label deciles so the probe is not an
    unrepresentative potency slice. The reference is excluded defensively -- it should
    already be absent from train_blind.jsonl, and we assert rather than trust."""
    items = sorted((s, v) for s, v in actives.items() if s != ref_smiles)
    if len(items) <= n:
        return items
    items.sort(key=lambda kv: kv[1])
    rng = random.Random(seed)
    buckets = [[] for _ in range(10)]
    for i, kv in enumerate(items):
        buckets[min(9, i * 10 // len(items))].append(kv)
    out, b = [], 0
    while len(out) < n:
        pool_b = buckets[b % 10]
        if pool_b:
            out.append(pool_b.pop(rng.randrange(len(pool_b))))
        b += 1
        if b > 1000:
            break
    return out[:n]


def pct(rank, total):
    return 100.0 * rank / total


def main():
    os.makedirs(pc.OUT_ROOT, exist_ok=True)
    pool = pc.verify_pool()
    pool_pairs = pc.pool_structures(pool)
    pool_smis = [s for s, _ in pool_pairs]
    print(f"pool structures: {len(pool_smis)}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dmap = digit_token_map(tok)
    if dmap is None:
        print("FATAL: digits are not single tokens; digit_exp impossible")
        sys.exit(3)
    print("loading base model (no LoRA) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map="cuda:0", dtype=torch.bfloat16)
    model.eval()

    # Gate the whole run on batching being numerically identical to the reference
    # path. Done on the target with the LONGEST prompt, because padding width is what
    # batching changes and long sequences are where it would show.
    vt = max(TARGETS, key=lambda t: len(pc.reference_of(t)["prompt"]))
    vref = pc.reference_of(vt)
    print(f"verifying batched == unbatched on '{vt}' "
          f"(longest prompt, {len(vref['prompt'])} chars) ...", flush=True)
    verify_batching(model, tok, dmap,
                    [prompt_for(vref["prompt"], s) for s in pool_smis[:VERIFY_N]])

    summary = []
    for target in TARGETS:
        ref = pc.reference_of(target)
        actives = pc.load_actives(target)
        probes = pick_probes(actives, ref["smiles"], PROBE_N, SEED)
        assert ref["smiles"] not in dict(probes), "reference leaked into the probe set"
        print(f"\n=== {target}: {len(actives)} actives, {len(probes)} probes, "
              f"reference {ref['name']}", flush=True)

        tmpl = ref["prompt"]

        # One batched pass over pool + probes + reference. Order is preserved, so the
        # three groups are sliced back out by position.
        probe_smis = [s for s, _ in probes]
        all_smis = pool_smis + probe_smis + [ref["smiles"]]
        t0 = time.time()
        scored = score_batch(model, tok,
                             [prompt_for(tmpl, s) for s in all_smis], dmap)
        dt = time.time() - t0
        print(f"    scored {len(all_smis)} molecules in {dt/60:.1f} min "
              f"({dt/len(all_smis):.3f} s/molecule, batch={BATCH_SIZE})", flush=True)

        np_ = len(pool_smis)
        nq = len(probe_smis)
        pool_greedy = [g for g, _ in scored[:np_]]
        pool_scores = [d for _, d in scored[:np_]]
        probe_scores = [{"smiles": s, "label": lab, "digit_exp": d}
                        for (s, lab), (_, d) in zip(probes, scored[np_:np_ + nq])]
        # reference, scored only to validate the surrogate -- ANSWER-DEPENDENT
        ref_d = scored[np_ + nq][1]

        vals = [v for v in pool_scores if v is not None]
        probe_vals = [p["digit_exp"] for p in probe_scores if p["digit_exp"] is not None]
        combined = vals + probe_vals
        n_comb = len(combined)

        # ---- F9, ANSWER-FREE: probe percentile among pool + probes
        probe_pcts = [pct(1 + sum(1 for v in combined if v < pv), n_comb)
                      for pv in probe_vals]
        # ---- F8, ANSWER-FREE: resolution of the pool scores
        f8_sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        f8_distinct = len(set(vals))
        f8_greedy_distinct = len({g for g in pool_greedy if g is not None})

        # ---- validation target, ANSWER-DEPENDENT
        ref_pct = (pct(1 + sum(1 for v in combined if v < ref_d), n_comb)
                   if ref_d is not None else None)

        row = {
            "target": target,
            "reference": ref["name"],
            "n_actives": len(actives),
            "n_probes": len(probe_vals),
            # answer-free
            "F9_probe_pct_median": round(statistics.median(probe_pcts), 2),
            "F9_probe_pct_q25": round(statistics.quantiles(probe_pcts, n=4)[0], 2)
                                if len(probe_pcts) > 3 else None,
            "F9_probe_frac_top10": round(
                sum(1 for p in probe_pcts if p <= 10) / len(probe_pcts), 3),
            "F8_pool_sd": round(f8_sd, 2),
            "F8_pool_distinct": f8_distinct,
            "F8_greedy_distinct": f8_greedy_distinct,
            "F8_resolution": round(f8_distinct / max(1, len(vals)), 4),
            # answer-dependent, validation only
            "LABEL_reference_pct": round(ref_pct, 2) if ref_pct is not None else None,
            "LABEL_reference_digit_exp": round(ref_d, 2) if ref_d is not None else None,
        }
        summary.append(row)
        print("  " + json.dumps({k: v for k, v in row.items() if k != "target"}),
              flush=True)

        with open(os.path.join(pc.OUT_ROOT, f"{target}_probe.json"), "w") as fh:
            json.dump({"target": target, "reference": ref, "seed": SEED,
                       "probe_n": PROBE_N, "row": row,
                       "probes": probe_scores, "probe_pcts": probe_pcts,
                       "pool_names": [r["name"] for _, r in pool_pairs],
                       "pool_digit_exp": pool_scores,
                       "pool_greedy": pool_greedy}, fh)

        # ---- REUSE ARTEFACT, not a by-product ----
        # Scoring the full 1,933-drug pool costs ~4x what this gate needs: a background
        # field for the probe percentile would be just as accurate on ~500 drugs. The
        # extra is bought deliberately, because NO base-model pool scoring exists
        # anywhere in this project (01/try16's scorer hard-requires a LoRA adapter and
        # exits 3 without one), and these are exactly the TxGemma-predict zero-shot
        # ARM LABELS the router's labelling step needs for these six targets.
        #
        # Written in the shape that step consumes -- drugbank_id keyed, so it joins to
        # disease_set_v1's answer_drugs without rerunning anything.
        with open(os.path.join(pc.OUT_ROOT, f"{target}_pool_base_scores.json"), "w") as fh:
            json.dump({
                "target": target,
                "model": MODEL,
                "adapter": None,
                "readout": "digit_exp",
                "lower_is_better": True,
                "pool_sha256_verified": True,
                "n_pool": len(pool_pairs),
                "scores": {r["drugbank_id"]: d
                           for (_, r), d in zip(pool_pairs, pool_scores)},
            }, fh)

    with open(os.path.join(pc.OUT_ROOT, "probe_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)

    # ---- the gate: does the answer-free probe track the answer-dependent reference?
    def spearman(xs, ys):
        def rank(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            r = [0.0] * len(v)
            for pos, i in enumerate(order):
                r[i] = pos + 1
            return r
        rx, ry = rank(xs), rank(ys)
        n = len(xs)
        mx, my = sum(rx) / n, sum(ry) / n
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
        return num / den if den else float("nan")

    ok = [r for r in summary if r["LABEL_reference_pct"] is not None]
    rho9 = spearman([r["F9_probe_pct_median"] for r in ok],
                    [r["LABEL_reference_pct"] for r in ok]) if len(ok) > 2 else float("nan")
    rho8 = spearman([r["F8_resolution"] for r in ok],
                    [r["LABEL_reference_pct"] for r in ok]) if len(ok) > 2 else float("nan")

    with open(os.path.join(pc.OUT_ROOT, "PROBE_REPORT.md"), "w") as fh:
        fh.write("# try03 — zero-shot probe: the chemistry arm's answer-free feature\n\n")
        fh.write(f"Base model `{MODEL}`, no LoRA. digit_exp readout, lower = more potent. "
                 f"{PROBE_N} probes per target, seed {SEED}, stratified by label decile.\n\n")
        fh.write("## Per target\n\n")
        fh.write("| target | ref | n_actives | F9 probe %ile (median) | F9 frac top-10% "
                 "| F8 resolution | F8 greedy distinct | LABEL ref %ile |\n")
        fh.write("|---|---|---|---|---|---|---|---|\n")
        for r in summary:
            fh.write(f"| {r['target']} | {r['reference']} | {r['n_actives']} | "
                     f"{r['F9_probe_pct_median']} | {r['F9_probe_frac_top10']} | "
                     f"{r['F8_resolution']} | {r['F8_greedy_distinct']} | "
                     f"{r['LABEL_reference_pct']} |\n")
        fh.write(f"\n## The gate\n\n")
        fh.write(f"Spearman(F9 probe median %ile, reference %ile) = **{rho9:.3f}** (n={len(ok)})\n\n")
        fh.write(f"Spearman(F8 resolution, reference %ile) = **{rho8:.3f}** (n={len(ok)})\n\n")
        fh.write("n=6 is small. Read the per-target table, not the correlation alone.\n")

    print(f"\n=== GATE ===")
    print(f"  Spearman(F9, reference %ile) = {rho9:.3f}   (n={len(ok)})")
    print(f"  Spearman(F8, reference %ile) = {rho8:.3f}")
    print(f"wrote {pc.OUT_ROOT}/")


if __name__ == "__main__":
    main()
