# Pre-registration — the router

**Committed 17-12-2026, before any router is fitted.** Nothing below may be changed once
labelling begins. If something here turns out to be wrong, the change is recorded as an
amendment with its date and reason, and the original stays.

This exists because every headline in Part 1 was overturned by a control set up in
advance, and none was spotted by eye. A threshold chosen after seeing a result is the
project's oldest and most repeated error.

---

## 1. The claim

> Given a rare disease, which of TxGNN, TxGemma-predict or Tanimoto-5NN will produce a
> usable candidate ranking is predictable **before running any of them**, from features
> that do not require knowing the correct drug.

Null result to be reported if it occurs: suitability is not predictable above baseline.

---

## 2. Evaluation set — frozen

`disease_set_v1.json`, sha256 `6fc600c1…`, built by `try01`. **364 diseases in 98
families.** Primary stratum: the 158 single-drug diseases. Robustness: the multi-drug
stratum with a top-k metric, and the limit-5 promiscuity variant (212 diseases, 103
families).

**The unit of statistical power is the family, not the disease.** All cross-validation
splits on `family`. No result is reported with 364 or 615 as its n.

---

## 3. Model class — three binary classifiers, not one 4-way

**Decided before fitting, on sample-size grounds.** A 4-way output (TxGNN / TxGemma /
Tanimoto / abstain) splits 98 families into roughly 25 per class. Three independent
binary classifiers each use all 98:

| classifier | question |
|---|---|
| `R_gnn` | will TxGNN rank the answer drug in the top decile of the pool? |
| `R_chem` | will TxGemma-predict? |
| `R_sim` | will Tanimoto-5NN? |

**Abstain is derived, not a class**: no arm's predicted probability clears its threshold.
This also makes abstention a tunable operating point rather than something fitted.

Model: **L2-regularised logistic regression**. Depth-2 decision tree as the
pre-specified alternative if calibration is poor. Nothing with more capacity — the
fitted weights *are* the scientific claim, so they must be readable.

Success label: answer drug in the **top 10%** of the 1,933-drug pool (rank ≤ 193).
Fixed now, before any label is computed. Reported for the top 5% and top 20% as
sensitivity, never as the headline.

---

## 4. Features — at most 4 per classifier

Measured collinearity on `graph_features_v1.csv` (n=364, Spearman) forced this. The
13 graph features are **4 blocks**, not 13 pieces of evidence:

| ρ | pair |
|---|---|
| **+1.000** | `proto_n_pool_drugs` ↔ `proto_drug_density` |
| +0.978 | `proto_gene_jaccard_max` ↔ `proto_gene_jaccard_mean` |
| +0.970 | `proto_n_drugs` ↔ `proto_n_pool_drugs` |
| +0.951 | `best_cos` ↔ `proto_cos_mean` |
| +0.919 | `proto_cos_mean` ↔ `proto_cos_2` |

`proto_drug_density` is `proto_n_pool_drugs / 3` whenever three prototypes exist, so it
carries **no information at all** — ρ = 1.000 is not a near-duplicate, it is the same
number rescaled. Admitting both would have double-weighted that block in the fit.

**One survivor per block**, chosen now:

### `R_gnn` — 4 features
| feature | block | why this one |
|---|---|---|
| `best_cos` | prototype similarity | already used by try24/25 with a published 0.2 bar |
| `proto_n_pool_drugs` | prototype drug-richness | pool-restricted, so comparable to the ruler |
| `proto_gene_jaccard_max` | prototype gene overlap | max beats mean on a 3-element set |
| `n_phenotypes` | node connectivity | strongest of the four (AUC 0.375, i.e. 0.625 inverted) |

### `R_chem` — 3 features
`F9_probe_pct_median`, `F8_resolution`, `n_actives`.

### `R_sim` — 3 features
`knn_loo_auc` (leave-one-out retrieval of held-out actives), `pool_active_coverage`,
`n_actives`.

**No feature may be added after labelling.** Features may only be *dropped*, and only for
a reason recorded here.

### Sign declaration
`n_phenotypes` and `disease_degree` are **inversely** related to prototype hits
(AUC 0.375 and 0.446), consistent with 03/try16: degree buys category placement, not
disease-specific signal. Declared now so an unflagged sign flip cannot be mistaken for a
finding.

---

## 5. Prohibited inputs

These require the answer and **must never enter a feature matrix**. They are validation
targets only, and carry a `LABEL_` prefix in every output file so a column selector
cannot pick them up by accident.

| forbidden | why |
|---|---|
| `proto_hit` / `LABEL_*` | intersects prototype drugs with the **true** answer |
| reference-drug zero-shot percentile | the 01 §12 triage rule's input |
| `beats_hard` | compares the reference to **its own** analogs |
| SMILES NLL of the reference | familiarity **of the answer** |
| max Tanimoto of reference to actives | similarity **of the answer** |

---

## 6. Validation

1. **Grouped leave-one-family-out CV.** 98 folds. Never split on disease.
2. **Baselines, all reported beside the router:**
   - always pick the single best arm overall;
   - **always pick Tanimoto-5NN** — the hard bar; it already wins outright on
     mastocytosis (11/1,933) and tyrosinemia;
   - random arm choice;
   - oracle (upper bound).
   **A router that does not beat always-Tanimoto is not a result**, and will be reported
   as such.
3. **Primary metric:** balanced accuracy of arm selection across families, with a
   bootstrap CI over families.
4. **Abstention** reported as a coverage/precision curve, not a single number.
5. **Held-out set:** 20% of families, drawn by seed 17 *before* fitting and untouched
   until the router is final. **Evaluated once.** Whatever it says is what is reported.
6. **Seeds by power calculation.** 01/try17 measured within-arm spreads of 35–55
   percentile points and concluded ~20 seeds are needed against sd ≈ 30. Rank-based
   labels are more stable than percentiles and are therefore primary. The resolvable
   effect size is computed and stated before Stage 3.

---

## 7. Gates already passed

| gate | result | date |
|---|---|---|
| answer-free graph features recover `proto_hit` | `best_cos` AUC **0.689**, n=364 | 17-12-2026 (try02) |
| answer-free chemistry probe tracks reference enrichment | job 25421169 running | — |

If the chemistry gate fails, `R_chem` is dropped and the paper reports that
TxGemma-predict has **no prospective router feature** — a finding, not a failure.

---

## 8. Amendments

*(none yet — append below with date and reason)*
