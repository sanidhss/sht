"""try02 -- the router's answer-free graph features, plus the surrogate validation.

ROUTER_PIPELINE.md §2 is the problem this script exists to solve. Almost every
predictor Part 1 identified is computed FROM THE KNOWN ANSWER, so a prospective
router -- which by definition faces a disease with no known drug -- cannot use any of
them. The strongest TxGNN predictor, `proto_hit`, is the clearest case:

    try24 resolve_and_audit.py:  ref_hits = sorted(set(info['ref']) & key_drugs[k])
    try16 analyze.py:            sum(drug_key2idx.get(d) in near for d in pos_by_query[q])

Both intersect the prototype neighbours' indicated drugs with the TRUE answer. On the
try16 sweep (n=120) proto_hit is decisive -- median_pct 0.074 (True) vs 0.792 (False),
beta -32.8, t -4.65 -- and it is unusable prospectively.

This script computes ANSWER-FREE substitutes and then measures, at n=364, whether they
recover proto_hit. If they do not, the TxGNN arm has no prospective router feature and
that is itself a reportable finding.

WHAT IS ANSWER-FREE HERE
  Everything in FEATURES below uses only: the disease's own graph neighbourhood, the
  neighbourhoods of OTHER (non-evaluation) diseases, and which drugs those other
  diseases are indicated for. None of it reads the query disease's answer drug.
  `proto_hit` and `ref_in_proto_drugs` are computed ONLY as validation labels and are
  clearly segregated in the output.

THE KEY SET, and why it excludes the evaluation diseases
  try25's best_cos_v3 takes keys = diseases with a `rev_indication` edge in the
  TRAINING split, which excludes whatever was held out. A prospective router faces a
  disease that is not in the graph's indication set, and its near-duplicates would not
  be either (03/try18: chylomicron retention disease carried Fabry's answer). So keys
  here = diseases with >=1 indication edge, MINUS every disease in disease_set_v1 and
  MINUS everything in the query's own family.

  This is deliberately conservative: a real deployment would have more keys available
  than this. Being conservative is the right direction -- it cannot manufacture signal.

  Doing it per-family rather than per-disease matters. Holding out only the query would
  leave its near-duplicate in the key set, which is exactly how 03/try18's Fabry result
  leaked.

PROFILE DEFINITION -- identical to try24/try25's 4-type profile, so the numbers are
comparable with the existing reliability audits. In raw kg.csv the relations are named
without TxGNN's internal `rev_` prefix:
    try24/25 PROFILE_RELS     kg.csv relation
    disease_disease           disease_disease
    rev_disease_protein       disease_protein
    disease_phenotype_positive disease_phenotype_positive
    rev_exposure_disease      exposure_disease

cosine(a,b) = |a & b| / sqrt(|a| * |b|) over sets of (node_type, node_index), which is
exactly try25's expression.

No TxGNN checkpoint and no trained embedding is needed: the prototype step is a
deterministic function of the graph. CPU only.
"""

import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict

SET_DIR = "/work/hdd/bisa/sshah21/results/router/disease_set"
SET_JSON = os.path.join(SET_DIR, "disease_set_v1.json")
SET_SHA = os.path.join(SET_DIR, "disease_set_v1.sha256")
KG = "/work/hdd/bisa/sshah21/primekg/kg.csv"
POOL_JSON = "/work/hdd/bisa/sshah21/results/equalized_pool/pool_v1.json"
OUT_DIR = "/work/hdd/bisa/sshah21/results/router/features"

PROFILE_RELS = {"disease_disease", "disease_protein",
                "disease_phenotype_positive", "exposure_disease"}
PROTO_NUM = 3
UNRELIABLE_COS = 0.2     # try24 config.py


def verify_set():
    expected = open(SET_SHA).read().split()[0].strip()
    actual = hashlib.sha256(open(SET_JSON, "rb").read()).hexdigest()
    if actual != expected:
        print(f"FATAL: disease_set sha256 mismatch\n  expected {expected}\n  actual   {actual}")
        sys.exit(2)
    d = json.load(open(SET_JSON))
    print(f"disease_set verified: {d['n_total']} diseases, "
          f"{d['n_families']} families, sha256 {actual}", flush=True)
    return d


def scan(eval_idx):
    """One pass. Builds the 4-type profile for EVERY disease, and the indicated-drug
    set for every disease (used for keys and for the validation label)."""
    prof = defaultdict(set)       # disease_idx -> {(type, idx)}
    ind = defaultdict(set)        # disease_idx -> {drugbank_id}
    with open(KG, newline="") as fh:
        for n, r in enumerate(csv.DictReader(fh)):
            if n and n % 2_000_000 == 0:
                print(f"  ...{n:,} rows", flush=True)
            rel, xt, yt = r["relation"], r["x_type"], r["y_type"]
            if rel in PROFILE_RELS:
                if xt == "disease":
                    prof[r["x_index"]].add((yt, r["y_index"]))
                if yt == "disease":
                    prof[r["y_index"]].add((xt, r["x_index"]))
            elif rel == "indication":
                if xt == "drug" and yt == "disease":
                    ind[r["y_index"]].add(r["x_id"])
                elif yt == "drug" and xt == "disease":
                    ind[r["x_index"]].add(r["y_id"])
    print(f"profiles: {len(prof):,} diseases; indication-bearing: {len(ind):,}", flush=True)
    return prof, ind


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dset = verify_set()
    diseases = dset["diseases"]
    pool_ids = {r["drugbank_id"] for r in json.load(open(POOL_JSON))}
    eval_idx = set(diseases)

    print(f"scanning {KG} ...", flush=True)
    prof, ind = scan(eval_idx)

    # candidate keys: indication-bearing diseases that are NOT in the evaluation set
    all_keys = {k for k in ind if k not in eval_idx and prof.get(k)}
    print(f"key pool (non-evaluation, indication-bearing, profiled): {len(all_keys):,}",
          flush=True)

    fam_members = defaultdict(set)
    for d, v in diseases.items():
        fam_members[v["family"]].add(d)

    rows = []
    for n, (d, v) in enumerate(sorted(diseases.items(), key=lambda kv: int(kv[0]))):
        if n and n % 50 == 0:
            print(f"  scored {n}/{len(diseases)}", flush=True)
        qp = prof.get(d, set())
        # keys minus the query's own family (near-duplicates would leak)
        keys = all_keys - fam_members[v["family"]]

        sims = []
        if qp:
            lq = math.sqrt(len(qp))
            for k in keys:
                pk = prof[k]
                inter = len(qp & pk)
                if inter:
                    sims.append((inter / (lq * math.sqrt(len(pk))), k))
        sims.sort(reverse=True)
        top = sims[:PROTO_NUM]

        # ---------- ANSWER-FREE FEATURES ----------
        best_cos = round(top[0][0], 4) if top else 0.0
        proto_drugs = set()
        for _, k in top:
            proto_drugs |= ind[k]
        proto_pool_drugs = proto_drugs & pool_ids

        # F3: gene-set overlap with the prototypes (genes only, not the full profile)
        qgenes = {i for t, i in qp if t == "gene/protein"}
        jacs = []
        for _, k in top:
            kg_ = {i for t, i in prof[k] if t == "gene/protein"}
            if qgenes or kg_:
                jacs.append(len(qgenes & kg_) / max(1, len(qgenes | kg_)))

        feat = {
            "disease_index": v["disease_index"],
            "disease_name": v["disease_name"],
            "family": v["family"],
            "stratum": v["stratum"],
            # F1
            "best_cos": best_cos,
            "reliable": best_cos >= UNRELIABLE_COS,
            "proto_cos_2": round(top[1][0], 4) if len(top) > 1 else 0.0,
            "proto_cos_3": round(top[2][0], 4) if len(top) > 2 else 0.0,
            "proto_cos_mean": round(sum(s for s, _ in top) / len(top), 4) if top else 0.0,
            # F2 -- answer-free stand-in for proto_hit
            "proto_n_drugs": len(proto_drugs),
            "proto_n_pool_drugs": len(proto_pool_drugs),
            "proto_drug_density": round(len(proto_pool_drugs) / max(1, len(top)), 3),
            # F3
            "proto_gene_jaccard_max": round(max(jacs), 4) if jacs else 0.0,
            "proto_gene_jaccard_mean": round(sum(jacs) / len(jacs), 4) if jacs else 0.0,
            # F4 -- carried through from the frozen set
            "n_genes": v["n_genes"],
            "n_phenotypes": v["n_phenotypes"],
            "disease_degree": v["disease_degree"],
            "n_disease_neighbours": v["n_disease_neighbours"],
            "n_keys_considered": len(keys),
            "proto_keys": [k for _, k in top],
        }

        # ---------- VALIDATION LABELS -- ANSWER-DEPENDENT, NOT ROUTER INPUTS ----------
        answers = set(v["answer_drugs"])
        feat["LABEL_proto_hit"] = bool(answers & proto_drugs)
        feat["LABEL_n_answer_in_proto"] = len(answers & proto_drugs)
        rows.append(feat)

    out_json = os.path.join(OUT_DIR, "graph_features_v1.json")
    with open(out_json, "w") as fh:
        json.dump(rows, fh, indent=1, sort_keys=True)

    cols = [c for c in rows[0] if c != "proto_keys"]
    with open(os.path.join(OUT_DIR, "graph_features_v1.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # -------- surrogate validation: do the answer-free features recover proto_hit? ----
    hit = [r for r in rows if r["LABEL_proto_hit"]]
    miss = [r for r in rows if not r["LABEL_proto_hit"]]

    def mean(rs, k):
        return sum(r[k] for r in rs) / len(rs) if rs else float("nan")

    def auc(key):
        """Mann-Whitney AUC of `key` separating proto_hit True from False."""
        if not hit or not miss:
            return float("nan")
        pairs = gt = 0
        hv = sorted(r[key] for r in hit)
        for m in miss:
            mv = m[key]
            for h in hv:
                pairs += 1
                gt += 1 if h > mv else (0.5 if h == mv else 0)
        return gt / pairs if pairs else float("nan")

    checks = ["best_cos", "proto_cos_mean", "proto_n_pool_drugs", "proto_drug_density",
              "proto_gene_jaccard_max", "n_genes", "disease_degree", "n_phenotypes"]
    report = [(c, mean(hit, c), mean(miss, c), auc(c)) for c in checks]

    with open(os.path.join(OUT_DIR, "FEATURE_REPORT.md"), "w") as fh:
        fh.write("# try02 — answer-free graph features\n\n")
        fh.write(f"{len(rows)} diseases, {len({r['family'] for r in rows})} families. "
                 f"Key pool {len(all_keys):,} non-evaluation diseases.\n\n")
        fh.write(f"`proto_hit` is True for **{len(hit)}** of {len(rows)} "
                 f"({100*len(hit)/len(rows):.1f}%).\n\n")
        fh.write("## Surrogate validation\n\n")
        fh.write("Can an answer-free feature recover `proto_hit`, which needs the answer?\n"
                 "AUC 0.5 = no information.\n\n")
        fh.write("| feature | mean (proto_hit) | mean (no hit) | AUC |\n|---|---|---|---|\n")
        for c, a, b, u in sorted(report, key=lambda r: -abs(r[3] - 0.5)):
            fh.write(f"| `{c}` | {a:.4f} | {b:.4f} | **{u:.3f}** |\n")
        fh.write(f"\n`best_cos` >= {UNRELIABLE_COS} (try24's reliability bar): "
                 f"{sum(1 for r in rows if r['reliable'])} of {len(rows)} diseases.\n")

    print("\n--- surrogate validation (AUC vs proto_hit) ---")
    for c, a, b, u in sorted(report, key=lambda r: -abs(r[3] - 0.5)):
        print(f"  {c:28s} hit={a:9.4f}  miss={b:9.4f}  AUC={u:.3f}")
    print(f"\nproto_hit True: {len(hit)}/{len(rows)}")
    print(f"wrote {OUT_DIR}/{{graph_features_v1.json,graph_features_v1.csv,FEATURE_REPORT.md}}")


if __name__ == "__main__":
    main()
