# try01 — build and freeze the router's evaluation set

## In plain terms

Part 1 studied 13 disease–drug pairs. That is far too few to fit a router on — a model
with ~12 inputs fitted on 13 examples and scored on those same 13 is not a measurement.
This step builds the larger list of diseases the router will be fitted and tested on,
freezes it, and fingerprints it, exactly as `06_equalized_pool/try01` did for the drug
pool.

**Nothing is scored here. This only builds the ruler.**

## Result

| | |
|---|---|
| diseases kept | **364** (158 single-drug) |
| independent families | **98** |
| `disease_set_v1.json` | `/work/hdd/bisa/sshah21/results/router/disease_set/` |
| sha256 | see `disease_set_v1.sha256` |

Every later router script verifies that sha256 before running, same contract as the pool.

## The filters, all pre-registered before any label exists

| | criterion | why |
|---|---|---|
| E1 | ≥1 `indication` edge to a drug in frozen `pool_v1` | the answer must be on the shared ruler |
| E2 | ≥1 `disease_protein` gene | needed for a gene-mediated path and for the chemistry arms |
| E3 | gene count in [1, 50] | excludes umbrella nodes that are not one disease |
| E4 | every answer drug has ≥2 PrimeKG edges | try12: a drug whose only edge is the held-out indication becomes an isolated node, gets an all-zero RGCN embedding and is scored **exactly 0.0**. Structurally unscoreable, not a miss. |
| E5 | disease degree ≥ 3 | below this there is no neighbourhood for a prototype; hereditary ATTR (4 edges) gave `best_cos` 0.000 |
| E6 | every answer drug is the answer for ≤10 diseases | see below — this one was added by a check firing |

## Two defects the checks caught

Both were found by controls written before the run, not by eye. Neither would have been
visible in the final numbers.

### 1. Family grouping on `disease_disease` alone does not capture leakage

The first run grouped diseases for cross-validation by connected components of the
`disease_disease` graph: 387 families. The known-13 audit then showed that **every
documented leakage pair in this project landed in a different family**:

| pair | families under L1 only | what it is |
|---|---|---|
| Fabry / chylomicron retention disease | fam_0111 / fam_0100 | try18 — the duplicate node carrying all 23 Fabry genes *and* a migalastat indication. The pair that voided Fabry's top-0.2%. |
| Gaucher / Niemann-Pick | fam_0047 / fam_0008 | try14/18 — the 2-hop sibling path driving miglustat's rank |
| MH of anesthesia / exercise-induced MH | fam_0177 / fam_0323 | sibling nodes, same drug |
| ATTRV122I / amyloidosis cluster | fam_0369 / fam_0022 | one entity split across four nodes |

If two diseases share an answer drug, a router trained on one has seen the other's
answer. Grouping now unions three link types — a `disease_disease` edge, **a shared
answer drug**, and gene-set Jaccard ≥ 0.5 — and the script asserts that no answer drug
spans more than one family. That assertion now passes (0 straddlers).

### 2. PrimeKG's indication edges are dominated by corticosteroids

With the fixed grouping, **509 of 615 diseases collapsed into a single family.** The
cause:

| drug | diseases it is the "answer" for |
|---|---|
| DB01380 cortisone | 83 |
| DB01234 dexamethasone | 82 |
| DB00860 prednisolone | 81 |
| DB00620 triamcinolone | 80 |
| DB00741 hydrocortisone | 79 |
| DB00443 betamethasone | 72 |

A "correct answer" of prednisolone for 81 rare diseases is symptomatic anti-inflammatory
care, not mechanism-specific repurposing. Keeping these would not test what the thesis is
about, would destroy grouped CV, and would **inflate every arm at once**: any method that
learns "rank corticosteroids highly" scores well on 80 diseases simultaneously. That is
03/try17's category-not-disease failure rebuilt into the ruler.

E6 removes them.

## Choosing E6's threshold without using a label

Family count is **not monotonic** in the promiscuity limit — loosening it buys diseases
but chains families together, so past ~5 it costs statistical power:

| max diseases per answer drug | diseases | single-drug | families |
|---|---|---|---|
| 3 | 137 | 87 | 85 |
| 5 | 212 | 119 | **103** |
| **10 (primary)** | **364** | **158** | **98** |
| 20 | 418 | 162 | 84 |
| 50 | 522 | 219 | 73 |
| no limit | 615 | 223 | 54 |

5 and 10 are within 5% on family count; **10 is primary because it retains ~70% more
diseases to fit on at essentially equal CV granularity.** The limit-5 set is the
pre-registered robustness check.

The criterion uses only graph structure — no label, no model, no result — so it cannot be
tuned toward an outcome. That it also retains every mechanism-specific drug already
studied is a consequence, not the reason.

## What this means for the thesis

**Statistical power is 98 families, not 364 diseases, and not 615.** Grouped CV splits on
`family`. Quoting 615 would be the same error as quoting a rank against the wrong decoy
pool — the number is real but it is not the unit the claim rests on.

Still: **98 independent units against the 13 Part 1 had.** That is the difference between
a router that can be cross-validated and one that can only be asserted.

## Files

- `build_disease_set.py` — the whole job; criteria, grouping, leak check, sensitivity sweep.
- `build_disease_set.sb` — CPU, 8 cores, ~30 s.
- Generated into `/work/hdd/bisa/sshah21/results/router/disease_set/`:
  `disease_set_v1.json`, `disease_set_v1.sha256`, `SET_REPORT.md`, `excluded.csv`.

## Runs

| job | what | outcome |
|---|---|---|
| 25420732 | L1-only grouping | 615 diseases, 387 families — grouping defect found by the known-13 audit |
| 25420756 | L1+L2+L3 grouping | 615 diseases, **54** families — corticosteroid chaining found by the family-size check |
| 25420787 | + E6 promiscuity limit | **364 diseases, 98 families**, leak check passes |
