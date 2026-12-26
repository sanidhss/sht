# 08_router — choosing the model before generating candidates

## In plain terms

Projects 01–03 each built a way to pick drugs for a rare disease, and Part 1's verdict
was that **none of them wins generally** — each works in its own data regime:

| arm | works when |
|---|---|
| TxGNN | the disease connects, through the map, to drugs that already treat similar diseases |
| TxGemma-predict | the target protein has a name and plenty of lab binding measurements |
| Tanimoto 5-NN | approved drugs happen to look like compounds already known to bind the target |

That is only useful if you can tell **in advance** which case you are in. This track
builds the thing that decides: given a new rare disease, predict which arm is worth
running — or that none is — before spending anything on candidate generation.

The claim being tested is not "model X is best." It is **"which model will work is
predictable, cheaply, without running any of them."**

See [`../07_structure_pipeline/ROUTER_PIPELINE.md`](../07_structure_pipeline/ROUTER_PIPELINE.md)
for the full design, and `PART2_PLAN.md` beside it for the structural layer that checks
the router's picks are biochemically real.

## The problem this track exists to solve

**Nearly every predictor Part 1 found needs the answer.**

| Part 1 predictor | why it cannot be used prospectively |
|---|---|
| zero-shot enrichment percentile (the 01 triage rule) | it is the percentile *of the reference drug* |
| `beats_hard` | compares the reference against *its own* analogs |
| SMILES NLL familiarity | familiarity *of the reference* |
| `proto_hit` (strongest TxGNN predictor) | "is the **true drug** indicated at a prototype disease?" |
| max Tanimoto to known actives | similarity *of the reference* |

A router faces a disease whose drug is unknown. So each one needs an answer-free
substitute, and each substitute has to be *shown* to recover what it replaces. That
validation is the work.

## Where things stand

| try | what | status |
|---|---|---|
| [try01](try01_17-12-2026_freeze-disease-set/README.md) | build and freeze the evaluation set | **done** — 364 diseases, 98 families |
| [try02](try02_17-12-2026_graph-features/README.md) | answer-free graph features + surrogate check | **done** — gate passes, AUC 0.689 |
| [try03](try03_17-12-2026_zeroshot-probe/README.md) | zero-shot probe for the chemistry arm | **running** — job 25421113, precheck passed |

### try01 — the ruler

Part 1 used 13 disease–drug pairs. A ~12-input router fitted on 13 examples and scored on
those same 13 is not a measurement. try01 builds the larger set: **364 diseases in 98
families**, frozen and fingerprinted like the drug pool.

Two defects were caught by checks written before the run:

1. **Grouping diseases by `disease_disease` edges does not capture leakage.** Every
   documented leakage pair in this project — Fabry/chylomicron retention disease,
   Gaucher/Niemann-Pick, the two malignant-hyperthermia nodes, ATTRV122I/amyloidosis —
   landed in a *different* family. Grouping now also unions on a shared answer drug, and
   the script asserts no answer drug spans two families.
2. **PrimeKG's indication edges are dominated by corticosteroids.** Cortisone is listed
   as the answer for 83 diseases, dexamethasone 82, prednisolone 81. They chained 509 of
   615 diseases into one family. These are symptomatic agents, not repurposing targets,
   and any method that learns "rank corticosteroids highly" would score well on 80
   diseases at once — 03/try17's category-not-disease failure, rebuilt into the ruler.

**Statistical power is 98 families, not 364 diseases.** Grouped CV splits on family.

### try02 — do the substitutes work?

`proto_hit` is True for 87 of 364 diseases. Recovering it with answer-free features only:

| feature | AUC |
|---|---|
| `best_cos` | **0.689** |
| `proto_cos_mean` | 0.682 |
| `proto_n_pool_drugs` | 0.670 |
| `proto_gene_jaccard_max` | 0.670 |
| `n_phenotypes` | 0.375 (inversely predictive) |

The gate passes — there is real, answer-free signal for the TxGNN arm. It is modest, the
five leading features are correlated rather than independent, and both should be stated
plainly rather than summed.

### try03 — the same question for the chemistry arm

01's triage rule keys on the enrichment percentile *of the reference drug*, which a
router does not have. try03 replaces it with the percentile of **40 held-out known
actives** — ChEMBL/BindingDB measurements against the protein, not clinical facts — and
tests whether the substitute tracks what it replaces across six targets. A CPU precheck
confirmed no reference drug appears in its own probe set. The GPU job is running.

## What has to be true before this is a result

All of this is fixed in [`PREREGISTRATION.md`](PREREGISTRATION.md), committed before any
router is fitted.

- **Grouped leave-one-family-out CV** — 98 folds, never split on disease.
- **Beat the baselines**: always-pick-one-arm, always-Tanimoto (the hard bar — it already
  wins outright on mastocytosis and tyrosinemia), random, and an oracle upper bound. A
  router that does not beat always-Tanimoto is not a result.
- **Three binary classifiers, not one 4-way.** A 4-way output splits 98 families into
  ~25 per class; three per-arm binary models each use all 98. Abstain becomes a derived,
  tunable operating point rather than a class competing for data.
- **At most 4 features per classifier.** Measured collinearity forced this: the 13 graph
  features are four blocks, and `proto_n_pool_drugs` ↔ `proto_drug_density` correlate at
  **ρ = 1.000** — the same number rescaled, carrying no information. One survivor per
  block, chosen before labelling.
- **Abstention is a real output.** TxGNN passed 1 of 13 targets cleanly; TxGemma won 2 of
  6 on the frozen pool. For most rare diseases the honest answer is "none of these will
  work," and saying so with calibrated confidence is useful.

## Conventions

Same as the rest of the repository: one dated folder per attempt, holding the code as it
stood, the real cluster logs, and a write-up of what was tried and what it showed —
failures included. Every script verifies the `pool_v1` and `disease_set_v1` sha256s
before running.
