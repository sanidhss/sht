# try03 — the zero-shot probe: can the chemistry arm be routed without the answer?

## In plain terms

01's best predictor says: score the correct drug zero-shot, and where it lands tells you
whether fine-tuning will help. The problem is in the first three words. A router faces a
disease whose correct drug is **unknown**, so that number does not exist.

This step replaces it with a measurement that uses no answer, and checks whether the
replacement says the same thing.

**This is a gate.** If it fails, TxGemma-predict has no prospective router feature at
all — which is a finding worth reporting, not a setback to hide.

## What is being replaced

From `01_txgemma_predict/README.md` §12:

> "Run zero-shot first. It costs one hour, no training."
> 1. zero-shot < 20th percentile → do not fine-tune. Ship the base model.
> 2. zero-shot > 45th and n_train > ~1,000 → fine-tune. Expect ~20th percentile.

with `r(zero-shot percentile, improvement) = +0.867`. The input is the enrichment
percentile **of the reference drug**.

## The substitution

The rule's real content is *"can the base model already separate true binders for this
target from the field?"* — and that is answerable with **any** known binder. Known
actives are legitimate prior knowledge for a disease whose approved drug is unknown: they
are ChEMBL/BindingDB measurements against the protein, not clinical facts.

| feature | definition | answer-free because |
|---|---|---|
| **F9** `zs_probe_enrichment` | hold out 40 known actives, score them against the frozen 1,933-drug pool with the base model, take their median percentile | `train_blind.jsonl` was built without the reference drug; the probes are ordinary measured actives |
| **F8** `zs_pool_spread` | sd and distinct-value count of `digit_exp` across the pool | uses no actives at all — only whether the model can resolve this target |

Two design points:

- **Probes are ranked among pool + probes**, not among the pool alone, so the measurement
  does not depend on whether an active happens to be an approved drug.
- **Probes are stratified by label decile** (seed 17), so a target is not judged on an
  unrepresentative slice of its potency range.

F8 exists because 01/try10 and try14 showed the dominant failure mode is output
degeneracy: on `cel`, greedy emitted 54–57 distinct values across 500 decoys (~89%
collapse). A target the model cannot resolve cannot be ranked, whatever the answer is.

## Readout

`digit_exp` only, lower = more potent (TDC normalized affinity, 0–1000). 01/try10
established that greedy returns the modal output rather than an estimate; greedy is
recorded here solely for the tie diagnostic.

Base model `google/txgemma-9b-predict`, **no LoRA**. `score_both`, `prompt_for` and
`digit_token_map` are reused verbatim from 01/try16's `score_pool_adapters.py`, which
hard-requires adapters and so could not be run directly.

## Targets

Six: `cf`, `fabry`, `attr`, `cel`, `mastocytosis`, `tyrosinemia`. Gaucher (ambroxol) and
NSIAD (tolvaptan) are excluded because their reference drugs are absent from `pool_v1`,
so there is no answer-dependent number to validate the surrogate against.

## Precheck (job 25421071, CPU, COMPLETED)

Run before spending any GPU time — probe selection and prompt substitution only, no model:

```
cf             actives= 1450 probes= 40 leak=False labels=(168,865) ref_label=584 prompt_ok=True
fabry          actives=   89 probes= 40 leak=False labels=(319,1000) ref_label=196 prompt_ok=True
attr           actives=  493 probes= 40 leak=False labels=(211,1000) ref_label=552 prompt_ok=True
cel            actives= 1501 probes= 40 leak=False labels=(155,755) ref_label=441 prompt_ok=True
mastocytosis   actives= 1501 probes= 40 leak=False labels=(149,743) ref_label=410 prompt_ok=True
tyrosinemia    actives=  179 probes= 40 leak=False labels=(115,827) ref_label=234 prompt_ok=True

PRECHECK PASS
```

`leak=False` on every target is the one that matters: the reference drug is not in its own
probe set. The script also asserts this at runtime rather than trusting the file.

Note `fabry` has only 89 actives, so its 40 probes are 45% of everything known about GLA.
Its F9 will be the least independent of the six and should be read with that in mind.

## The gate

Spearman between F9 (answer-free) and the reference percentile (answer-dependent) it
replaces, across the six targets, plus the per-target table.

**n=6 is small.** The per-target table is the evidence; the correlation is a summary of
six points and must not be quoted on its own. A clear direction with one explicable
outlier is a pass; no direction is a fail.

## Batching

Nothing in this project batches — 01/try16 measured ~0.4–0.65 s/molecule at batch size 1.
That is tolerable for this gate (~2–2.5 h) but not for what follows: the router's
labelling step is 364 targets × 1,933 drugs ≈ **704k generations, ~98 GPU-h unbatched
against ~15–20 batched.** It is the largest GPU line in the router plan, so batching is
introduced and validated *here*, where it is cheap to check.

`score_batch` uses `BATCH_SIZE = 16` with **left padding**, which is mandatory rather
than stylistic: these are decoder-only causal LMs, and with right padding generation
continues from pad tokens, so the first generated position is not the first answer token
and every digit lands in the wrong place value.

Per-sequence width is still taken from *that sequence's own* greedy output, never a
batch-wide maximum — a batch-wide width would silently reintroduce the try10 fixed-width
bug for every short answer in the batch.

**The run self-gates.** `verify_batching()` compares batched against the unbatched
reference on 120 molecules of the longest-prompt target, before any real scoring.
`score_both` is kept as the reference implementation and must not be deleted.

### The gate fired, and the gate was wrong (job 25421169)

First version demanded `|digit_exp_batched − digit_exp_ref| < 1e-3`. All 24 molecules
"failed" — but the **greedy integers matched exactly** on every one (436, 402, 525, 436,
545, …). That is the diagnostic that matters: if left padding or position handling were
broken, the generated tokens themselves would differ, and wildly. They did not.

Only `digit_exp` drifted, by at most **2.2 on a value of ~470 (0.46%)**. The cause is
bf16: batching changes matmul reduction order and kernel selection, so logits differ in
the last bits. A `1e-3` *absolute* tolerance on a ~470-magnitude value is ~2e-6 relative —
far below bf16's ~3 decimal digits. **The tolerance was wrong, not the code.**

Rewritten to check the thing that actually protects the results:

| | check | bound |
|---|---|---|
| 1 | greedy integers identical — the padding check | exact, hard fail |
| 2 | `digit_exp` relative drift | ≤ 2% |
| 3 | **rank stability** — Spearman and max displacement | ρ ≥ 0.999, shift ≤ 5% of n |

Every number downstream is a rank or a percentile in a 1,933-drug field, so what must be
stable is the *ordering*, not the float. For scale: 01/try17 measured within-arm **seed**
spreads of 35–55 percentile points. A rank perturbation of a few places in 1,933 is ~0.1
percentile — two orders of magnitude below noise this project has already accepted. That
is measured here, not assumed.

The verification sample went 24 → 120, because a displacement bound has no resolution on
a handful of molecules.

## The full pool is scored deliberately, and reused

This gate only needs a background field to rank probes against; ~500 drugs would give
essentially the same percentile at a quarter the cost. The full 1,933 is bought on
purpose, because **no base-model pool scoring exists anywhere in this project** —
01/try16's scorer hard-requires a LoRA adapter and exits 3 without one — and these are
exactly the TxGemma-predict zero-shot **arm labels** the labelling step needs for these
six targets.

So each target also writes `<target>_pool_base_scores.json`, keyed by `drugbank_id` so it
joins straight onto `disease_set_v1`'s `answer_drugs` with nothing re-run. If that
artefact were not produced, the extra 4× would be waste.

## Status

| job | outcome |
|---|---|
| 25421113 | cancelled while queued (unbatched) — no GPU spent |
| 25421169 | **FAILED** at the batching gate after 28:30. Not a code fault: the tolerance was wrong (see above). ~14 min of that was model load. |
| 25443519 | running — corrected gate, 120-molecule rank-stability check |

The job prints its own s/molecule per target — use that figure to cost the labelling run.

Model load takes ~14 min off Lustre, which is a fixed overhead worth amortising: the
labelling step should score many targets per job rather than one.

Results are written to
`/work/hdd/bisa/sshah21/results/txgemma_lora_orphan/router_try03_zeroshot_probe/`:
`<target>_probe.json`, `<target>_pool_base_scores.json`, `probe_summary.json`,
`PROBE_REPORT.md`.

## Files

- `zeroshot_probe.py` — the job. `score_both` is the reference implementation, `score_batch` the batched path, `verify_batching` the gate between them.
- `pool_common.py` — snapshot of 01/try16's helper, `OUT_ROOT` repointed. Snapshotted
  rather than imported, per that file's own rationale: a try folder holds the exact code
  that ran, and the sha256 check is what makes that safe.
- `precheck.py` / `precheck.sb` — CPU precheck, no GPU.
- `zeroshot_probe.sb` — GPU job.
