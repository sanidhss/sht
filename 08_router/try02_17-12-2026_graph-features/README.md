# try02 — answer-free graph features, and whether they work

## In plain terms

The router has to choose a model for a disease whose drug is **unknown**. Part 1's best
predictor for the graph arm, `proto_hit`, asks "is the true drug already prescribed for
one of this disease's three nearest look-alike diseases?" — it contains the answer, so a
real router cannot use it.

This step computes substitutes that never look at the answer, then checks at n=364
whether they recover it.

## Result: they do, modestly

`proto_hit` is True for **87 of 364** diseases (23.9%). Separating those 87 from the
other 277 using only answer-free quantities:

| feature | mean (proto_hit) | mean (no hit) | AUC |
|---|---|---|---|
| `best_cos` | 0.2879 | 0.2172 | **0.689** |
| `proto_cos_mean` | 0.2219 | 0.1733 | **0.682** |
| `proto_n_pool_drugs` | 18.40 | 12.23 | **0.670** |
| `proto_gene_jaccard_max` | 0.2242 | 0.1016 | **0.670** |
| `proto_drug_density` | 6.13 | 4.08 | **0.669** |
| `n_genes` | 12.07 | 9.99 | 0.527 |
| `disease_degree` | 44.18 | 58.03 | **0.446** |
| `n_phenotypes` | 7.13 | 15.67 | **0.375** |

AUC 0.5 is no information. **The gate passes**: five answer-free features sit at
0.67–0.69, so a prospective router has something real to work with for the TxGNN arm.

This is modest, not decisive, and it should be reported that way. 0.69 is a usable signal
for a triage decision, not a prediction.

### Two features are inversely predictive, and that is consistent with try16

`n_phenotypes` (AUC 0.375) and `disease_degree` (0.446) point the *wrong* way: the more
connected a disease node, the **less** likely its answer sits in its prototype
neighbourhood. That matches 03/try16's finding that degree buys category placement rather
than disease-specific signal — a richly-connected node attracts generic prototypes.

Inverted (1 − AUC = 0.625, 0.554) they are informative features in their own right. They
are kept, with the sign documented, because an unflagged sign flip is the kind of thing
that silently inverts a fitted weight.

## The five leading features are not five pieces of evidence

Measured afterwards on the same file (Spearman, n=364):

| ρ | pair |
|---|---|
| **+1.000** | `proto_n_pool_drugs` ↔ `proto_drug_density` |
| +0.978 | `proto_gene_jaccard_max` ↔ `proto_gene_jaccard_mean` |
| +0.970 | `proto_n_drugs` ↔ `proto_n_pool_drugs` |
| +0.951 | `best_cos` ↔ `proto_cos_mean` |
| +0.919 | `proto_cos_mean` ↔ `proto_cos_2` |

`proto_drug_density` is `proto_n_pool_drugs / 3` whenever three prototypes exist, so
ρ = 1.000 is not a near-duplicate — it is **the same number rescaled, carrying no
information at all.** Admitting both to a fit would have silently double-weighted that
block.

So the 13 features here are **four blocks**: prototype similarity, prototype
drug-richness, prototype gene overlap, and node connectivity. A fitted router will not
get 5 × 0.69.

[`../PREREGISTRATION.md`](../PREREGISTRATION.md) fixes one survivor per block —
`best_cos`, `proto_n_pool_drugs`, `proto_gene_jaccard_max`, `n_phenotypes` — chosen
before labelling. All 13 are still written out, because dropping a column from the
*output* would prevent anyone checking this decision later.

## How the key set was chosen, and why it is conservative

Prototypes are selected from "key" diseases — those carrying at least one indication
edge. Following try25's `best_cos_v3`, keys come from the *training* graph, so anything
held out is excluded. Here:

> keys = indication-bearing, profiled diseases **minus every disease in
> `disease_set_v1`** **minus the query's own family**

The second exclusion is the one that matters. Holding out only the query would leave its
near-duplicate available as a prototype — which is precisely how 03/try18's Fabry result
leaked, via *chylomicron retention disease* carrying all 23 Fabry genes and a migalastat
indication.

This leaves **994 keys** out of 1,363 indication-bearing diseases. A real deployment
would have more keys than this, so the measurement is conservative: it cannot manufacture
signal, only miss some.

## Definitions, matched to the existing audits

The 4-type profile is identical to try24/try25's `PROFILE_RELS`, so these numbers are
comparable with the reliability audits already in the repository. In raw `kg.csv` the
relations lack TxGNN's internal `rev_` prefix:

| try24/25 | `kg.csv` |
|---|---|
| `disease_disease` | `disease_disease` |
| `rev_disease_protein` | `disease_protein` |
| `disease_phenotype_positive` | `disease_phenotype_positive` |
| `rev_exposure_disease` | `exposure_disease` |

`cosine(a,b) = |a ∩ b| / sqrt(|a|·|b|)` over sets of `(node_type, node_index)` — exactly
try25's expression. `best_cos` is the top-1 cosine over the key set.

**No TxGNN checkpoint is needed.** The prototype step is a deterministic function of the
graph, so this is CPU-only and runs in about four minutes.

By try24's reliability bar (`best_cos ≥ 0.2`), **190 of 364** diseases qualify.

## Answer-dependent quantities are segregated, not omitted

`LABEL_proto_hit` and `LABEL_n_answer_in_proto` are written to the output, prefixed
`LABEL_`, and are **validation targets only**. They must never enter a router feature
matrix. The prefix exists so that a later script selecting columns by name cannot pick
them up by accident.

## Files

- `graph_features.py` — one streaming pass over `kg.csv`, prototypes, features, validation.
- `graph_features.sb` — CPU, 8 cores, 96 G, ~4 min.
- Generated into `/work/hdd/bisa/sshah21/results/router/features/`:
  `graph_features_v1.json`, `graph_features_v1.csv`, `FEATURE_REPORT.md`.

## Runs

| job | outcome |
|---|---|
| 25420830 | COMPLETED, ~4 min. 364 diseases, 98 families, 994 keys, `proto_hit` 87/364. |
