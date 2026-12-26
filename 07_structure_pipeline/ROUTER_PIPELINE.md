# The router: pick the model before generating candidates

**Status: design, 16-12-2026.** Supersedes the framing of `PART2_PLAN.md`, which that
document keeps as the structural-validation layer (§7 here).

---

## 1. The deliverable

```
rare disease
     │
     ▼
[1] INGEST          resolve to a PrimeKG node + protein target(s) + candidate pool
     │
     ▼
[2] PRE-FLIGHT      ~12 answer-free features, ≤1 GPU-h + CPU-minutes per disease
     │
     ▼
[3] ROUTE           TxGNN │ TxGemma-predict │ Tanimoto-kNN │ ABSTAIN
     │                    with a calibrated confidence
     ▼
[4] GENERATE        run only the selected arm over the frozen 1,933-drug pool
     │
     ▼
[5] VALIDATE        structural chain on the shortlist (AF3/Boltz-2/Rosetta/ProLIF/MM-GBSA)
```

The thesis claim is **[2]+[3]**, not [4]. Part 1 already settled [4]: no arm wins
generally, and each has a documented data regime. The contribution is that *which arm
will work is predictable in advance, cheaply, without running any of them.*

That is a better claim than "which model is best," it is falsifiable, and it survives a
null result — "suitability is not predictable" is publishable given how carefully Part 1
rules out the alternatives.

---

## 2. The central technical problem: every Part 1 predictor needs the answer

This is the single most important finding in this document, and it invalidates the
pre-flight rules as currently written.

A prospective router sees a disease with **no known drug**. But almost every quantity
Part 1 identified as predictive is computed *from the known correct drug*:

| Part 1 predictor | evidence | why it cannot be used prospectively |
|---|---|---|
| zero-shot enrichment percentile (the §12 triage rule) | `r(ZS, improvement) = +0.867`; rule correct on 6/8 | It is the percentile **of the reference drug** among decoys. Unknown if the drug is unknown. |
| `beats_hard` | only legitimate True in 8 targets (gaucher) | Compares the reference against **its own** top-3 analogs. |
| SMILES NLL familiarity | migalastat 0.2 %ile, tafamidis 70.2 | Familiarity **of the reference**. |
| `proto_hit` | strongest TxGNN predictor: n=120, β −32.8, t −4.65; median_pct 0.074 (True, n=82) vs 0.792 (False, n=38) | "Is the **true drug** indicated at one of the 3 prototype diseases?" Contains the answer outright. |
| max Tanimoto similarity of reference to known actives | fabry 1.000 (leak), attr 0.435 | Similarity **of the reference** to actives. |

**Using any of these in a router is the same class of error that voided eight Part 1
results.** The §12 triage rule is additionally a retrospective fit: thresholds were
chosen after seeing all eight targets, and it is reported as 6/8 on those same eight.

### 2.1 Answer-free surrogates — the actual contribution

Each predictor is replaced by a quantity computable with no knowledge of the answer.
These are the router's real feature set, and validating them is the experiment.

| # | answer-free feature | replaces | cost | source |
|---|---|---|---|---|
| F1 | `best_cos` — best cosine to the 3 prototype diseases | (already answer-free) | CPU-sec | try20/24/25 |
| F2 | `proto_indication_density` — number of pool-drug indication edges carried by the 3 prototype diseases | `proto_hit` | CPU-sec | **new** |
| F3 | `proto_gene_overlap` — Jaccard of the disease's genes with each prototype's | `proto_hit` | CPU-sec | **new** |
| F4 | disease node degree; gene count; symptom count | (already answer-free) | CPU-sec | try16 sweep |
| F5 | `n_actives` — distinct measured compounds for the target in ChEMBL/BindingDB/PubChem | (already answer-free) | DB query | try14/16 |
| F6 | `pool_active_maxsim` — max Tanimoto of **any pool drug** to the known actives | max_sim(reference, actives) | CPU-min | **new** |
| F7 | `pool_active_coverage` — fraction of pool within Tanimoto ≥0.4 of any active | — | CPU-min | **new** |
| F8 | `zs_pool_spread` — sd / distinct-value count of zero-shot digit_exp scores over the **whole pool** | zero-shot reference percentile | ~1 GPU-h | **new** |
| F9 | `zs_probe_enrichment` — zero-shot percentile of **held-out known actives** (not the approved drug) among the pool | zero-shot reference percentile | same run as F8 | **new** |
| F10 | `target_degree_min` — minimum train-split degree over pool drugs (the try12 isolated-node check) | (already answer-free) | CPU-sec | try12/13 |
| F11 | has a named protein target; has a sequence; has a solved structure | — | lookup | — |
| F12 | `indication_edge_present` — does the disease node carry ≥1 indication edge at all | — | CPU-sec | try26 |

**F9 is the key substitution.** The triage rule's real content is "can the base model
already separate true binders for this target from the field?" That is answerable with
*any* known active, and known actives are legitimate prior knowledge for a disease whose
drug is unknown. Hold out a few actives from the ChEMBL set, score them against the pool
zero-shot, and read the enrichment. Same ~1 GPU-h, no answer required.

---

## 3. The abstain class is a first-class output, not a fallback

Part 1's honest tally:

- TxGNN: 13 targets, **1** clean pass (MH/dantrolene, 11/1,933, 458+ elsewhere).
- TxGemma-predict on the frozen pool: 6 testable, **2** wins over Tanimoto.
- Tanimoto: wins outright on mastocytosis (11/1,933, 0.57%) and tyrosinemia.

So for most rare diseases **the correct output is "none of these will work."** A router
that says so, with calibrated confidence, saves real compute and is an honest result. It
also inverts the usual framing: the paper's useful claim is as much *when not to bother*
as *which to pick*.

Report abstention as a proper operating point: coverage (fraction routed) against
precision (fraction of routed diseases where the chosen arm actually succeeds), as a
curve, not a single number.

---

## 4. Scaling n from 13 to ~250 — the publication unlock

**At n=13 this is an anecdote.** Fitting a 12-feature router on 13 points and reporting
accuracy on those same points is exactly the §12 triage rule's flaw at larger scale. No
amount of structural validation repairs it.

Measured directly from PrimeKG `kg.csv` against the frozen pool (16-12-2026):

| filter | diseases |
|---|---|
| ≥1 indication edge to a drug in `pool_v1` | **1,214** |
| … and ≥1 `disease_protein` gene | **822** |
| … and **exactly one** pool drug (clean single-answer eval) | **250** |
| … and 1–50 genes | **224** |

Written to `/work/hdd/bisa/sshah21/results/equalized_pool/disease_candidates.json`.

**224–250 diseases with a single unambiguous answer and a gene-mediated path is a
publication-grade evaluation set**, and it is already on disk. This is the highest-value
action in the entire Part 2 plan.

### 4.1 Why labelling 250 diseases is affordable

Labels need each arm's outcome per disease, which sounds like 250 × 3 full runs. It is not:

- **TxGNN** — try26's trick. Each trained model holds out only its own disease, so every
  *other* disease is already unblinded under it; blinded cells need the disease in the
  holdout set. The try16 connectivity sweep already held out **120 diseases together** in
  one run and scored them all. Batched holdout of ~25 diseases per run ⇒ ~10 runs × 3
  seeds ≈ 210 GPU-h at try24 rates. **Carry over try26's edge audit**: 23 of 160
  edge-bearing cells were blind despite not being in the holdout list — inferring
  eligibility from the holdout list alone mis-scores 14%.
- **TxGemma-predict** — zero-shot only. try15 scored 8 targets in 53 min. Zero-shot is
  also the correct arm to label, because §12 says fine-tuning converges everything into a
  34.8-mean band regardless. ~250 targets ≈ 30 GPU-h.
- **Tanimoto-kNN** — CPU-only, seconds per target.

Per-disease label cost is roughly **1 GPU-h**, dominated by TxGNN. ~250 GPU-h total,
which fits the ~2,700 h allocation with room for the structural layer.

### 4.2 The honest constraint

Not all 250 will be labelable. Expected attrition: no mappable UniProt target (kills the
TxGemma and Tanimoto arms), `n_actives` below ~40 (try14's "untrainable" floor), the
try12 isolated-node condition (drugs whose only edge is the held-out indication score
exactly 0.0 and are not evaluable), and PrimeKG annotation errors of the kind already
found for NSIAD/tolvaptan and the two ATTR nodes with no tafamidis edge at all.

**Budget for ~40% attrition and pre-register the exclusion criteria.** A target excluded
after seeing its result is the oldest error in this project.

---

## 5. Validation protocol

Non-negotiable, and it is what separates this from the §12 rule.

1. **Leave-one-disease-out cross-validation** over the labelled set. Router fitted
   without the disease it is scored on, every time.
2. **Grouped folds.** Fabry and Gaucher correlate 0.957 at the ranking level; the two MH
   nodes are siblings; the four tafamidis amyloidosis nodes are one entity. Split by
   *disease family*, not by node, or the CV leaks. Use the prototype-neighbour graph to
   define groups.
3. **Baselines the router must beat**, reported side by side:
   - always pick the single best arm overall;
   - always pick Tanimoto-kNN (the hardest bar — it already wins outright twice);
   - random arm choice;
   - oracle (upper bound).
   **A router that does not beat "always Tanimoto" is not a result.**
4. **Pre-register** features, model class, abstention threshold and the primary metric
   before fitting. Commit it dated.
5. **Model class: keep it small.** ~12 features and ~150 usable diseases permits logistic
   regression or a depth-2 tree, not a gradient-boosted ensemble. Report feature weights —
   interpretability is the point, because the weights *are* the scientific claim about
   what makes a disease suited to each architecture.
6. **Seeds set by power calculation, not habit.** try17 is explicit: within-arm spreads
   of 35–55 percentile points, no blind-vs-unblind difference significant on any of six
   targets, and **~20 seeds per arm needed against sd ≈ 30**. Ranks are more stable than
   percentiles, so prefer a rank-based label and state the resolvable effect size up
   front.
7. **A frozen held-out set.** Reserve ~20% of diseases, untouched until the router is
   final. One evaluation, reported whatever it says.

---

## 6. Expected scientific content

The weights answer a question nobody has asked at this scale:

> Which properties of a rare disease determine whether a knowledge-graph model, a
> chemical language model, or plain similarity search is the right tool?

Part 1 already predicts the shape, which makes these falsifiable rather than exploratory:

- **TxGNN should win** where the prototype neighbourhood is drug-rich and the disease has
  a gene-mediated path to the drug's target. The sole clean pass is exactly this: RYR1 is
  on both MH nodes and is dantrolene's target. Predicts F1/F2/F3 dominate.
- **TxGemma-predict should win** where a named target has abundant bioactivity data and
  the base model already separates actives from the field. Predicts F5/F9.
- **Tanimoto should win** where the pool contains close analogs of known actives —
  mastocytosis, a kinase target with abundant kinase actives, `pool_active_maxsim` 0.692.
  Predicts F6/F7.
- **Abstain** where `best_cos` < 0.2, `n_actives` < 40, and `pool_active_maxsim` is low.

If the fitted weights match these, the router is mechanistically interpretable and Part 1
becomes its derivation rather than a prelude. That is the paper.

---

## 7. Where the structural layer fits

`PART2_PLAN.md` stays, re-pointed. It is no longer "which model is best, adjudicated by
physics." It is the **orthogonal evidence layer** that the router's picks are
biochemically real rather than rank-metric artifacts:

- **Claim C3**: candidates from the router-selected arm are more biochemically plausible,
  under a pipeline calibrated on known complexes, than candidates from the arms it
  rejected. Measured as enrichment over property-matched random.
- The stereochemistry probe (`PART2_PLAN.md` §7a) stands unchanged and gains force here:
  TxGemma-predict scores migalastat and all three diastereomers identically (331, against
  real labels 196/925/754/993), and Morgan-2 fingerprints are stereo-blind, so the
  Tanimoto arm fails identically. **Both** routed arms share a blind spot that physics
  resolves — which is precisely an argument for the structural stage, not a complaint
  about it.
- Scope it to the 4–5 targets in `PART2_PLAN.md` §6a. The structural layer validates the
  router; it does not need to cover all 250.

---

## 8. Publication framing — realistic

Three claims, in dependency order:

| claim | needs | without it |
|---|---|---|
| **C1** suitability is predictable from answer-free pre-flight features | §2.1 surrogates + n≈150 labelled | nothing |
| **C2** the router generalises and beats always-Tanimoto under grouped LODO | §5 | a retrospective fit, like §12 |
| **C3** router-selected candidates are biochemically enriched | `PART2_PLAN.md` | a benchmarking paper |

**On venue, plainly:** C1+C2 at n≈150–250 with grouped LODO and a held-out set is a
strong methods paper — *Nature Communications*, *Nature Machine Intelligence*,
*Briefings in Bioinformatics*, *Journal of Cheminformatics*. Adding C3 is what lifts it
toward the first two. *Nature* proper would additionally require prospective
experimental confirmation — a wet-lab result on a disease the router selected and whose
drug was genuinely unknown — which is outside this thesis's scope and resources. Planning
for *Nature Communications* and over-delivering is the right posture; planning for
*Nature* and under-delivering is how the scope slips.

**The single largest determinant of venue is n, not pipeline sophistication.** 250 > 13
matters more than any tool in §7.

**The project's strongest asset is its error record.** Eight retracted headlines, each
caught by a control set in advance, documented with the mechanism. Reviewers rarely see
that. The honest-record table belongs in the paper, not just the repo — it is evidence of
method quality, and it pre-empts the exact questions a referee would raise.

---

## 9. Build order

1. **Freeze the evaluation set.** Promote `disease_candidates.json` to a hashed
   `disease_set_v1.json` with written exclusion criteria, the same discipline as
   `pool_v1`. ~1 day, CPU.
2. **Implement the answer-free features** (§2.1), F2/F3/F6/F7 first — all CPU. Verify on
   the 13 known diseases that each reproduces the direction of the answer-dependent
   predictor it replaces. *If a surrogate does not track its original, say so and drop
   it.* ~1 week, CPU.
3. **F8/F9 zero-shot probe.** One GPU job over the 13 known targets to confirm the probe
   enrichment tracks the reference enrichment it replaces. ~10 GPU-h. **Gate: if it does
   not track, the TxGemma arm has no prospective router feature, and that is itself a
   finding to report.**
4. **Label the frozen set.** Batched TxGNN holdouts (~10 runs), TxGemma zero-shot,
   Tanimoto CPU. ~250 GPU-h.
5. **Pre-register**, then fit and cross-validate (§5). CPU.
6. **Held-out evaluation.** Once.
7. **Structural layer** (`PART2_PLAN.md`) on the 4–5 targets, in parallel with 4–6.

Steps 1–3 are cheap, almost entirely CPU, and decide whether the rest is worth running.
Step 3 is the real gate.

---

## 10. Open decisions

1. **Single-drug (n=250) or multi-drug (n=822) evaluation set?** Single-drug is cleaner
   to score; multi-drug is larger and permits a top-k hit metric. Recommend single-drug
   for the primary analysis, multi-drug as a robustness check.
2. **Is zero-shot the right TxGemma label?** §12 says fine-tuning converges everything to
   a 34.8-mean band, so zero-shot is both cheaper and arguably more informative. Fine-tuning
   250 targets is not affordable regardless.
3. **Abstention threshold** — set by cost ratio (GPU-hours wasted on a bad route vs a
   missed opportunity), and fixed before the held-out run.
4. **Does TxGemma-chat re-enter as a fourth arm?** Recommend no. The 239-fold
   phrasing swing makes its label irreproducible, and a router cannot select an arm whose
   output depends on wording.
5. **Carry `PART2_PLAN.md` §11's five decisions forward** — they are unchanged.
