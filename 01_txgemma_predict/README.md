# TxGemma-predict — the chemistry approach

## What this is

A language model adapted to a chemistry task. It is shown a drug's chemical structure and
a protein, and asked to output a number: how tightly do these stick together? That number
is used to rank drugs.

**It never sees the disease map.** Its evidence is chemical structure plus laboratory
binding measurements.

"Fine-tuning" below means taking the general-purpose model and training it further on
examples specific to one protein. The central finding is about when that helps.

## The two real findings

**1. You can predict whether training will help, before doing it.**

Fine-tuning pulls every target toward the same middling result regardless of where it
started. A target the base model already handles well usually gets *worse*; one it
handles badly usually gets better. The starting point is measurable in about an hour of
computing time, so the decision to train can be made in advance rather than after days of
work.

The deliverable here is that triage rule, not a working screening tool. Full numbers in
section 12.

**2. Against a fair drug list, the model only ties a trivial baseline.**

The baseline is plain chemical look-alike matching — rank drugs by how similar they look
to compounds already known to bind the target. No AI involved.

On the shared 1,933-drug list (try16, all six testable targets finished 25-11): two
genuine wins, one apparent win that is an artifact, three losses. Roughly even.

On the older, easier list of 500 unrelated decoys the same comparison read 1 win, 1 tie,
6 losses — which is how we learned the old list was not a neutral yardstick.

## Read the numbers with care

Most figures in this file are superseded, and the arc below records why:

- Everything before try09 is void — the "hard" decoys were present in training, and the
  model was trained about three times too long with nothing to check against.
- Everything before try10 used a scoring method that returned the most common answer
  rather than an estimate.
- try15 showed scores shift by up to 31 percentage points when *only* the list of wrong
  answers changes. That is larger than most differences being measured, and is why the
  frozen shared list exists.

- **try17 (complete 28-11) found that 3 seeds cannot measure anything here.** Within-arm
  seed spreads reach 35–55 percentile points — as large as the differences being
  reported. No blind-vs-unblind difference is significant on any of the six targets.
  Read every single-seed percentile in this file, try16's included, as a draw from a wide
  distribution rather than a measurement, and prefer `abs_label_error` where it exists.

try16 is the only set of numbers directly comparable with the TxGNN arm.

## Attempt log — all 17 tries

The technical record, kept in full including the failures. This section assumes
familiarity with the tooling; the summary above does not depend on it.

1. **try01/try02** — zero-shot: failed. Root cause is data coverage, not a broken
   pipeline: BindingDB has 0 records for GLA, 17 for GBA1, and the one real ABL1/imatinib
   hit is filed under a different sequence identity (BCR-ABL fusion) than what was asked.
2. **try03** — first LoRA fine-tune on real ChEMBL data: looked like a win (migalastat
   #1 of 7), but the test used only easy, unrelated negative drugs.
3. **try04** — added real hard negatives (structural near-misses): the try03 win didn't
   hold up. Diagnosed as SMILES-string memorization, not real structure-activity
   learning.
4. **try05 (current)** — added SMILES augmentation + more data sources (BindingDB,
   PubChem BioAssay) + EC50 support. Gaucher now genuinely passes the hard-negative
   test; Fabry improved but still fails (ties rather than misidentifies). A scope bug
   (shared target list with the chat-reasoning project) caused this run to also attempt
   2 unintended targets and time out before finishing.

5. **try06** — fixed the scope-coupling bug (`TARGETS_TO_RUN` env var, both
   scripts) and ran CF/TTR as their own deliberate, isolated run through the
   *unmodified* pipeline — the real test of whether the general approach extrapolates
   beyond lysosomal-enzyme chaperones. Job 22546141 COMPLETED: **CF passes** (beats
   all 3 real structural analogs), **TTR fails** (same one-score collapse as Fabry,
   and additionally loses to easy negatives). See try06's Result for the diagnosis.

6. **try07** — tests whether the Fabry/TTR failures are about training-data
   volume by retraining **Gaucher** (passes at 1,208) on a random **493**-compound
   subset, matching TTR's count exactly. Same target, mechanism, pipeline, reference
   and hard negatives; volume is the only variable, which breaks the confound in the
   4-target pattern. 3 seeds. Job 22660248 COMPLETED: **0/3 collapsed, 2/3 passed**
   — the volume hypothesis is dead. Exposed instead that the reference prediction swings
   785/408/480 across seeds (real 685), i.e. single-run verdicts are noise-dominated.

7. **try08** — output-resolution probe. A measurement, not a fix: loads the
   four already-saved adapters and counts how many *distinct* scores each can emit
   across ~310 molecules (200 MaxMin-diverse and novel, 50 held-in as a memorization
   control, 50 reference-neighbours, 9 eval anchors). The 9-molecule hard-negative test
   cannot distinguish "those molecules really are similar" from "the model only has a
   few output values." If the score scale is coarse, small gaps like Gaucher's 691-vs-661
   are rounding, library ranking collapses into a few tie-groups, and more data cannot
   fix it. Inference only, no training. Job 22660579 COMPLETED: **no quantization
   ceiling** (min_gap=1 everywhere), but the memorization control fired on all four
   adapters, and it surfaced that **all 12 hard negatives are in their training sets**.

8. **try09 (current)** — leak-free eval harness. Rebuilds the measurement rather than the
   model: hard negatives held out **by scaffold** (so near-copies cannot stand in for
   them), scaffold-split validation set with best-epoch selection (there was previously no
   validation set at all), a 500-decoy **enrichment percentile** replacing the unstable
   5-drug test, and 3 seeds reported as a distribution. Separates the two questions that
   were conflated in one pass/fail: *category* (enrichment) vs *within-family* (hard
   negatives) — the four targets fail at different levels. CF and TTR first, one job each.
   Job 22996488 (TTR) COMPLETED, 22996487 (CF) TIMED OUT after 1 of 3 seeds.
   **`best_epoch = 0` in all 4 completed runs** — the old 3-epoch pipeline, which had no
   validation set, trained ~3x past optimum, which alone explains the memorization. TTR
   goes from failing everything to **2/3 seeds passing** with seed spread of 41 points
   (vs 377 on the old pipeline); CF's leaky clean pass does **not** reproduce. See try09's
   Result.

9. **try10 (current)** — distribution-based scoring. Tests whether the output degeneracy
   that survived every try09 fix is a **readout artifact**: all scores to date came from
   `model.generate(...)` with no sampling argument, i.e. greedy decoding, which returns the
   *modal* output rather than an estimate. Compares greedy against a K=16 sampling mean and
   a digit-logit expectation on the same four saved adapters and try08's exact 200-molecule
   set, so the readout is the only variable. No training. Job 23130595 COMPLETED:
   **degeneracy was largely a readout artifact** — Gaucher's 791 falls from 51% of novel
   compounds to **5.5%** under digit-logit expectation, no retraining. But ranking did not
   uniformly improve, and **Fabry's apparent category-level success was a mode artifact**
   (15.5 → 83.0 percentile, worse than chance). See try10's Result.

## Sections 1-6: why everything before try10 is void

Condensed — these verdicts are all retracted, and section 7 supersedes the reasoning
behind them. Kept for the record of *how* each was caught.

1. **Over-training (try09).** `best_epoch = 0` in all four runs; the script ran a fixed 3
   epochs and never checked held-out data. A mundane and complete explanation for the
   memorization try08 measured. Fix: stop at epoch 0, never train without a validation
   set.
2. **The hard-negative test leaked (try09).** All 12 hard negatives were in their own
   training sets; only the reference was held out, so the test pitted generalization
   against memorization. **Fabry's stereochemistry diagnosis is most likely an artifact of
   this.**
3. **Fixing the harness inverted the target ranking.** TTR went from "worst target" to
   2/3 seeds passing; CF went from "only genuine success" to failing its one completed
   seed. "CF good, TTR hopeless" does not survive. CF had n=1 and needed a re-run before
   asserting the reverse.
4. **Most seed instability was over-training, not the task.** TTR's spread across seeds
   fell from 377 points to 41 once training stopped at epoch 0.
5. **The scoring method was returning the most common answer, not an estimate (try10).**
   Every score before this used greedy decoding. Switching to a digit-logit expectation
   dropped Gaucher's modal value from 51% of novel compounds to 5.5%. The correction that
   mattered: **Fabry's apparent top-15.5% was entirely an artifact of its collapse value
   happening to be a low number** — honestly scored it ranks 83rd percentile, worse than
   chance, making it the weakest of the four rather than the second strongest. Honest
   ranking: CF 14.0, Gaucher 29.0, TTR 45.0, Fabry 83.0.
6. **Tie-groups remained the open problem.** TTR assigned one value to ~40% of a
   500-compound set, which makes any shortlist arbitrary. Validation loss stayed far above
   training loss within epoch 0, so epoch-level stopping was too coarse.

### 7. THE CAUSE, found 04-11-2026 (try13): success tracks the *base model's* prior, not the training data

This is the most important finding in the project so far, and it reframes everything
above it. All four targets were scored on the **untouched base model, zero-shot** — no
LoRA, no gradients, nothing learned:

| target | drug | SMILES NLL %ile (familiarity) | zero-shot digit %ile | zero-shot beats_hard | fine-tuned digit %ile |
|---|---|---|---|---|---|
| gaucher | ambroxol | **5.4** | **18.4** | **True** | 0.2 / 0.2 / 0.8 |
| fabry | migalastat | **0.2** | 15.2 | False | 44.0 / 48.6 / 48.0 |
| cf | lumacaftor | 42.4 | 79.2 | False | 9.6 / 34.8 / 42.0 |
| attr | tafamidis | **70.2** | 74.6 | False | 57.0 / 50.8 / 84.8 |

**Ambroxol is the only drug in this project that beats its hard negatives before any
training exists** — the single `True` in that column, and the only target that passes.
Gaucher's result is therefore a **pre-existing base-model prior that LoRA sharpened**
(18.4 → 0.2 percentile), not knowledge built from 1,208 training compounds.

**TTR's cause:** tafamidis is the only reference drug that is both unfamiliar to the base
model (NLL 70.2 percentile — the only one above the decoy median, raw NLL 11.30 vs
ambroxol's 7.04) and has no zero-shot signal (74.6 percentile). There is no prior to
sharpen. Fine-tuning does produce real learning — greedy 75.2 → 26.3 mean, digit_exp 74.6
→ 64.2 mean — but from a cold start, 476 compounds whose nearest relative is a
0.34-Tanimoto stranger only reach chance.

**Why four structural hypotheses all died.** Each asked "what does TTR's *training data*
lack that Gaucher's has," and each died because Gaucher has *less* of it (label range,
scaffold presence, nearest-neighbour support, compound count — see
`try11_30-10-2026_step-level-stopping/README.md`). They died because the question was
wrong. The knowledge Gaucher uses is not in its fine-tuning data; it is in pretraining.
Nothing measurable inside the fine-tuning data could have separated these two targets.

**Fabry is training damage, not a knowledge gap.** Migalastat is the *most* familiar
molecule of the four by a wide margin (NLL 2.83 vs decoy median 10.14 — 499 of 500 decoys
are less familiar) and scores 15.2 percentile zero-shot. Every fine-tuned Fabry number is
worse: 44–49 (try12) and 83 (try11). **Zero-shot is the best result Fabry has ever
produced.** The diastereomer collapse is also a base-model property, not a data-volume
artifact: zero-shot greedy returns **331 for migalastat and all three diastereomers**,
identically, with real labels 196/925/754/993. This retires the long-recorded root cause
("only 89 real training compounds") permanently.

**Familiarity alone is not the predictor** — migalastat is the most familiar and fails.
What sorts all four targets correctly is **zero-shot hard-negative discrimination**:
whether the base model can already tell the drug from its closest real analogs.

**The usable finding for rare diseases generally:** whether this pipeline will work on a
given orphan drug is measurable up front, **in one GPU-hour, with no training.** Score
the drug and its analogs zero-shot and check whether it separates. That is a screening
criterion applicable to any orphan target, and it predicted all four outcomes here —
which is a far more transferable result than a per-disease post-mortem.

### 8. CF and Fabry, final numbers (try11 job 23400943, try12 job 23400706)
- **CF: 2/3 seeds beat hard negatives on both readouts, but enrichment is 9.6 / 34.8 /
  42.0 (spread 32.4).** Real learning happened — zero-shot was 79.2 — but the spread is
  too wide to call a pass. The selection check **FAILED for 2 of 3 seeds** (full
  all-variants validation ranked the runner-up checkpoint better), so even CF's 228–254
  distinct validation molecules are too few to resolve its curve. Val minimum is at step
  204–312, always inside epoch 0.
- **Fabry: cross-validation fixed the instrument and the answer is a clean negative.**
  6-fold scaffold CV put the optimum at 0.420 epochs with a clean interior minimum; 3
  seeds at that point give digit_exp 44.0 / 48.6 / 48.0 — **spread collapsed from 38.4 to
  4.6.** The try11 inconclusiveness *was* the 11-molecule checking set. What the
  trustworthy measurement says is chance.

### Next steps, in order
1. **Re-frame the thesis claim around what try13 found.** The defensible result is not
   "TxGemma-predict ranks chaperones for orphan targets" — it is "whether it can is
   predictable before training, from a one-hour zero-shot measurement, and we have the
   criterion that sorted four targets correctly." That is a positive, transferable finding
   about rare diseases generally, which was the stated requirement.
2. **Decide whether fine-tuning should be kept at all for targets with a strong prior.**
   Fabry is strictly better zero-shot, and Gaucher's gain (18.4 → 0.2) is the only case
   where LoRA clearly helps. Worth testing zero-shot against fine-tuned on the full
   3,417-drug approved library (`/work/hdd/bisa/sshah21/results/reasoning_screen/chembl_approved.json`,
   built by the chat track) rather than 500 decoys.
3. **CF needs a wider validation set before its numbers mean anything** — its selection
   check failed on 2 of 3 seeds. Cross-validation, as done for Fabry in try12, is the
   known fix.
4. `NEXT_PHASE_diverse_structural_training.md` is now **superseded, not just pending**:
   it was designed to fix structural discrimination in the fine-tuning data, and try13
   shows the fine-tuning data is not where the discrimination comes from.

### 9. New targets vs the original four (try14, partial — 12-11-2026)

Two of try14's four runnable targets have finished (`cel`, `tyrosinemia`). The same job
also ran the rebuilt RDKit descriptor baseline over **all eight** targets, so for the
first time the original four have a non-LLM comparison in identical units.

**Enrichment percentile, digit_exp readout, mean over 3 seeds (lower = better, 50 = chance):**

| target | try | n_train | model | kNN | ridge | best baseline | model wins? |
|---|---|---|---|---|---|---|---|
| gaucher | 11 | ~1010 | **0.4** | 21.6 | 65.6 | 21.6 | **yes, decisively** |
| cf | 11 | ~1190 | 28.8 | 52.6 | 29.4 | 29.4 | tie (28.8 vs 29.4) |
| fabry | 11 | 60 | 35.2 | 26.4 | 97.0 | 26.4 | no |
| attr | 11 | ~390 | 64.2 | 31.0 | 42.8 | 31.0 | no |
| cel | 14 | ~1260 | 20.6 | **5.8** | 16.6 | 5.8 | no |
| tyrosinemia | 14 | ~135 | 35.3 | 26.8 | 45.2 | 26.8 | no |

**The new targets did not perform worse than the old ones.** cel's 20.6 is the
second-best enrichment in the project, better than CF, Fabry and TTR. What changed is
that the baseline is now in the table, and against it the model wins once — Gaucher,
which try13 showed is a base-model prior LoRA sharpens rather than something learned
from the training data. Everything else is a loss or a tie. **The original four were
already losing to a Tanimoto k-NN; nobody had measured it.**

**More data did not help.** cel has the most training compounds of any target in the
project (~1,260, above Gaucher's ~1,010) and lands 50x worse than Gaucher on enrichment.
This is consistent with try07's downsampling result and with try13: data volume is not
the lever.

#### The hard-negative test does not mean the same thing on both sets

Gaucher and CF pass `beats_hard` 3/3; both try14 targets fail 0/3. That gap is not a
performance difference. Reading the eval sets shows the test is constructed differently
because the targets are different, in two ways.

**1. The original four's hard negatives are genuinely distinct molecules. Three of
try14's are the reference drug.** Hard negatives are the top-3 Tanimoto neighbours of
the reference with no identity check, and similarity to a salt, tautomer or
stereo-unannotated copy is ~1.0:

| set | target | hard negatives are |
|---|---|---|
| original | gaucher | 3 unrelated brominated scaffolds |
| original | cf | 3 distinct thiazole/pyridine analogs |
| original | fabry | 3 true diastereomers of migalastat |
| original | attr | 3 real xanthone analogs |
| try14 | cel | **imatinib mesylate** (CHEMBL1642 — the reference plus a counterion) + 2 real analogs |
| try14 | tyrosinemia | **both enol tautomers of nitisinone** + 1 real analog |
| try14 | mastocytosis | **staurosporine twice** (with and without stereo annotation, identical 14.7 nM label) + 1 stereoisomer |

ChEMBL lists salt and tautomer forms as separate molecule entries with their own
activity records. Deduplication is by canonical SMILES, which does not merge them. The
original four's reference drugs happen to appear once each; imatinib and nitisinone do
not, because they have far larger medicinal-chemistry literatures.

**2. On the original four the drug is the most potent molecule in its neighbourhood. On
the new oncology targets it is not — by design.**

```
original:  fabry   migalastat  40.4 nM  vs  390000 / 45000 / 920000 nM   clean
           attr    tafamidis    839 nM  vs   13000 / 10000 /  12000 nM   clean
           gaucher ambroxol   10979 nM  vs   50000 / 10000 / 100000 nM   one near-tie
           cf      lumacaftor  1293 nM  vs    5385 /  1294 /   3990 nM   one exact tie

try14:     mastocytosis midostaurin 57.2 nM  vs  14.7 / 14.7 / 0.2 nM    ALL MORE POTENT
           nsiad        tolvaptan    3.4 nM  vs  1200 /  8.0 / 3.0 nM    one inversion
```

Midostaurin is the approved drug for selectivity and ADME, not raw KIT potency;
staurosporine is the more potent pan-kinase inhibitor and is undruggable for exactly
that reason. **A correct model must fail mastocytosis's `beats_hard`.**

This is the structural point, and it limits the thesis claim: the hard-negative test as
designed only poses a well-formed question for diseases where potency *is* the whole
story — chaperones and stabilisers, i.e. the original four. For oncology kinase
inhibitors, "rank the drug above its close analogs" is the wrong question, because the
drug was never selected for being the best binder.

#### What got better

The step-selection audit passed **6/6 seeds** on try14 against **4/6** in try11 (CF
failed 2 of 3, TTR 1 of 3). The new targets have more validation molecules, so the
stopping point is better determined. CF's instability is CF's, not the method's.

Greedy's failure mode is also now unambiguous: on cel it produced 54–57 distinct values
across 500 decoys (~89% collapse) against digit_exp's 239–253, with a cross-seed spread
of 47.6 vs 4.6. Report digit_exp.

### 10. The corrected picture, all eight targets (try14 + try15, 22-11-2026)

Supersedes the reading in section 9, which was written on 2 of 8 targets and on a
zero-shot control that had only ever been run on the original four.

**Everything below uses the 8-target decoy pool.** Section 11 explains why that matters.

| target | zero-shot | fine-tuned | best baseline | fine-tuning did | vs baseline |
|---|---|---|---|---|---|
| fabry | 10.0 | 35.2 | 26.4 | **damaged** | baseline |
| gaucher | 11.0 | **0.4** | 21.6 | sharpened | **model** |
| mastocytosis | 14.6 | 77.9 | 20.8 | **destroyed** | baseline |
| cf | 47.8 | 28.8 | 29.4 | learned | tie |
| attr | 58.0 | 64.2 | 31.0 | nothing | baseline |
| tyrosinemia | 86.6 | 35.3 | 26.8 | learned a lot | baseline |
| cel | 94.2 | 20.6 | 5.8 | learned a lot | baseline |
| nsiad | 96.6 | 16.0 | 9.2 | learned a lot | baseline (2/3 seeds win) |

**Fine-tuning produces the largest effects in this project — up to 80 percentile points.**
The earlier conclusion that it adds nothing was drawn from four targets, two of which
happened to have strong base-model priors, and it does not survive contact with the new
four. cel and nsiad start *actively wrong* (94.2, 96.6 — the real drug ranked among the
least potent of 501) and end at 20.6 and 16.0.

**But it converges everything to the same band.** Nothing finishes below ~16 except
Gaucher; nothing finishes above ~65 except mastocytosis. Targets starting at 87–97 are
pulled down to 16–35; targets starting at 10–15 are pushed up to 35–78. The honest
description is that **LoRA is teaching the task's output distribution more than the
target's chemistry** — which simultaneously explains the gains and the damage.

**Damage is a repeatable failure mode, not a Fabry quirk.** Of the three targets whose
base model had a good prior, two were degraded: fabry 10.0 → 35.2 and mastocytosis
14.6 → 77.9. Only Gaucher improved from a good start.

**Against the bar: 1 win, 1 tie, 6 losses.** Every target fine-tuning rescued, a Tanimoto
k-NN had already solved better. That verdict is unchanged from section 9 and is the one
robust result.

**Zero-shot screening does not generalise.** Only gaucher passes `beats_hard` zero-shot
legitimately. Mastocytosis also passes, but its analogs are genuinely more potent than
midostaurin, so that pass is a factual error the flag records as success. n = 1 over
eight targets.

### 11. Enrichment percentiles are decoy-pool-dependent (try15)

`build_decoys()` pools every other target in `ALL_TARGETS`, so that list defines the
yardstick. Re-scoring the original four zero-shot against an 8-target pool instead of
try13's 4-target pool moved every number, one by 31 points:

| target | try13 (4-pool) | try15 (8-pool) | shift |
|---|---|---|---|
| gaucher | 18.4 | 11.0 | −7.4 |
| cf | 79.2 | 47.8 | **−31.4** |
| fabry | 15.2 | 10.0 | −5.2 |
| attr | 74.6 | 58.0 | −16.6 |

Same model, same drugs, same prompts. Only the comparison set changed. A wider pool holds
more molecules the model rates as potent, lifting the reference's rank.

**No percentile in this project is comparable across tries unless both used the same
`ALL_TARGETS`.** The ordering is stable under both pools, so try13's conclusions hold and
its numbers do not transfer. Every table in the thesis must state its decoy pool. In
particular, try11's fine-tuned numbers for the original four are 4-pool and cannot be
differenced against try15's 8-pool zero-shot — which is why the table in section 10 shows
direction for those four rather than a delta.

### 12. THE PATTERN: what makes txgemma-predict succeed (25-11-2026)

Derived from all eight targets with zero-shot, fine-tuned and baseline numbers measured
on matched yardsticks. This supersedes "success tracks the base model's prior"
(section 7), which was right about the mechanism and wrong about the direction.

#### The governing law: fine-tuning moves every target to the same place

| | spread across 8 targets |
|---|---|
| before fine-tuning (zero-shot) | sd 37.5, range 10.0-96.6 |
| after fine-tuning | sd 25.3, range 0.4-77.9 |

```
r(zero-shot percentile, improvement) = +0.867
r(zero-shot percentile, final)       = -0.216
```

**Where a target starts predicts almost perfectly how much it changes, and almost
nothing about where it ends up.** The landing zone is a band: mean 34.8, median 32.0
percentile. LoRA is not learning each target's chemistry; it is learning the task's
output distribution and dragging everything onto it.

Confirmed directly on predictions, not just ranks (try16). Across six targets the model
predicted 453, 525, 556, 560, 597, 787 for true labels of 234, 441, 584, 196, 410, 552 --
and **a constant predictor of 410 beats it on absolute accuracy, MAE 123 vs 186.**

#### Two regimes follow

**Regime 1 -- the base model already has a prior (zero-shot < 20). Fine-tuning usually
destroys it.**

| target | zero-shot | fine-tuned | |
|---|---|---|---|
| fabry | 10.0 | 35.2 | **harmed** |
| gaucher | 11.0 | **0.4** | helped |
| mastocytosis | 14.6 | 77.9 | **harmed badly** |

2 of 3 damaged. Gaucher is the sole exception and the only target with both a strong
prior *and* ~1,200 training compounds.

**Regime 2 -- cold start (zero-shot > 45). Fine-tuning reliably helps, and data volume
orders the outcome.**

| target | n_train | zero-shot | fine-tuned |
|---|---|---|---|
| cel | 1484 | 94.2 | **20.6** |
| cf | 1425 | 47.8 | 28.8 |
| nsiad | 1092 | 96.6 | **16.0** |
| attr | 477 | 58.0 | 64.2 |
| tyrosinemia | 177 | 86.6 | 35.3 |

4 of 5 helped, by up to +80.6 points. `Spearman(n_train, final percentile) = -0.60`.

**This reconciles try07.** Downsampling showed volume "didn't matter" -- but try07 tested
it on Gaucher, a regime-1 target where volume is irrelevant because the prior does the
work. Volume matters only in the cold-start regime.

#### The usable rule

Run zero-shot first. It costs one hour, no training (try15 scored eight targets in 53
minutes).

1. **zero-shot < 20th percentile -> do not fine-tune.** The prior is better than what
   you will land on. Ship the base model.
2. **zero-shot > 45th and n_train > ~1,000 -> fine-tune.** Expect ~20th percentile.
3. **zero-shot > 45th and n_train < 500 -> marginal.** Expect 35-65th; attr got worse.
4. **Never expect better than ~16th percentile.** Nothing except Gaucher has beaten it.

Applied retrospectively the rule is right on 6 of 8; the misses are gaucher (+10.6, the
regime-1 exception) and attr (-6.2, within seed noise).

#### What this means for the thesis claim

The honest framing is **not** "a fine-tuned LLM ranks chaperones correctly." It is:

> LoRA fine-tuning on bioactivity data moves any target to a fixed ~30th-percentile band
> regardless of where it began. That is a large gain for targets the base model cannot
> handle and a large loss for targets it can, and the deciding variable -- measurable in
> one GPU-hour before committing to any training -- is the base model's zero-shot
> performance, not the quantity or quality of the training data.

The deliverable is the **triage rule**, not the screening tool.

### 13. The equalized pool itself: scope, and what it changed (try16 complete, try17 queued)

try15's lesson was that a percentile is a statement about a candidate set. try16/try17
therefore drop the 500-decoy field entirely and score `06_equalized_pool/try01`'s
**pool_v1: 1,933 real approved drugs, sha256-verified inside every scoring script** --
the same field the TxGNN arm re-ranked onto in try25. The question becomes the
deployment question: how deep a shortlist of approved drugs must a screen carry before
the right drug is in it.

**This is what flipped the baseline verdict.** The decoy field was flattering the
Tanimoto 5-NN non-uniformly, by up to 56 points and in both directions:

| target | kNN on 500 decoys | kNN on 1,933 real drugs | shift |
|---|---|---|---|
| mastocytosis | 20.8 | **0.57** | far better |
| tyrosinemia | 26.8 | 18.42 | better |
| cel | 5.8 | 17.80 | worse |
| attr | 31.0 | 57.32 | much worse |
| cf | 29.4 | 71.03 | much worse |
| fabry | 26.4 | 85.83 | far worse (leak) |

Measured before any adapter ran, so it is a property of the yardstick, not of the model.
**No percentile in this project is comparable across tries unless both used the same
candidate set, and every table in the thesis must state its pool.**

#### Result: all six evaluable targets (try16, complete 25-11-2026)

Blinded `digit_exp`, mean of 3 seeds, against the Tanimoto 5-NN on the same pool. Lower
is better; chance is 49.90.

| target | LoRA | kNN | verdict |
|---|---|---|---|
| cel | **10.28** | 17.80 | model |
| cf | **38.89** | 71.03 | model |
| fabry (crossval) | 40.49 | 85.83 | **artifact** — kNN is leak-flagged, inadmissible |
| tyrosinemia | 48.77 | **18.42** | kNN |
| attr | 68.62 | **57.32** | kNN |
| mastocytosis | 63.34 | **0.57** | kNN, by ~100x |

2 genuine wins, 1 artifact, 3 losses — roughly even. On the old 500-decoy field the same
comparison read 1 win / 1 tie / 6 losses, which is the clearest single demonstration that
the decoy field was not a neutral yardstick.

#### Scope: 6 targets, not 8 — and the one that matters most is missing

Ambroxol and tolvaptan are absent from pool_v1 by canonical structure (ambroxol is not
`max_phase=4` in ChEMBL; tolvaptan's UniChem partner is a different ChEMBL record from
the library's). **Nothing was substituted** -- tolvaptan's UniChem partner CHEMBL4303142
is the same record try14 used as nsiad's *hard negative*, a 350x weaker stereoisomer, so
spiking it would have swapped the drug for its own decoy.

So **gaucher -- this project's only target that ever beat its hard negatives, and the
only one to finish below the ~16th-percentile floor -- cannot be placed on the shared
ruler at all.** That is a limitation of the pool, not of the model, and it lands squarely
on the thesis's stated Fabry+Gaucher proof-of-concept pair. It needs an explicit
decision: drop it, or re-freeze as `pool_v2` with a curated ChEMBL-id override table,
reported as such.

#### No hard-negative result in either try

Carried forward from try14: the selection takes the top-3 Tanimoto neighbours with no
identity or potency check, so on 3 of 4 new targets it picked the reference drug in
disguise (imatinib mesylate, both nitisinone enol tautomers, staurosporine twice), and
on mastocytosis the negatives are genuinely more potent than midostaurin -- so a correct
model must fail that test. The pool rank is the number that means something.

#### try17 (unblinded ceiling) -- complete 28-11-2026

Injecting the reference with its own measured label is not sufficient to unblind it.
Two mechanisms would have silently re-blinded it: the scaffold holdout **deletes** the
injected reference on fabry and cel (their hard negatives are their close analogs), and
the scaffold validation split puts it in validation rather than training on 4 of 18
seed-runs. **Without both fixes "unblinded" would have been false on half the targets.**
The script now exits 6 rather than reporting an unblinded number if the reference is not
in the training pool.

Finding 1: unblinding does **not** let a 5-NN ace the task -- k=5 averaging dilutes the
exact match, and the rank is set by the other 1,932 drugs' scores, not the reference's.
Finding 2: Morgan-2 is stereo-blind, so migalastat's four nearest actives sit at
similarity **exactly 1.000** with labels 925/754/993 against its own 196 -- which is why
fabry's kNN baseline is inadmissible rather than merely bad.

All 18 GPU tasks then completed on the standing `gpuA40x4` partition overnight 27→28-11.
Four more findings, in rough order of how much they change the project:

**Finding 4 -- three seeds cannot measure this.** Paired by seed, no blind→unblind
difference is significant on any of the six targets (n=3; largest |t| = 3.37 on attr
against 4.30 required). Within-arm spreads: cf 43.8 points blind, mastocytosis 55.3
unblind, tyrosinemia 52.3 blind. The spread is the size of the effect. Resolving a
20-point shift against sd ≈ 30 needs ~20 seeds per arm, not 3. **This is the main
deliverable of try17 and it applies retroactively to try16.**

**Finding 5 -- `abs_label_error` is the metric that survives.** It dodges both the
potency confound and most of the seed noise. Unblinded (the model was shown the exact
label): cf ±42, cel ±95, attr ±124, mastocytosis ±129, tyrosinemia ±140, **fabry ±384**.

**Finding 6 -- fabry is a learning failure, not a representation failure.** Finding 2's
inference does *not* transfer from the fingerprint to the language model. 220 of 445
fabry training records carry an `@` stereo descriptor and the reference is
`OC[C@H]1NC[C@H](O)[C@@H](O)[C@H]1O` -- TxGemma *can* see the stereochemistry. Shown
migalastat at 196 alongside its three diastereomers at 754/925/993, it still predicts
580 ± 38, regressing to the degeneracy class rather than reproducing the label it was
handed. A stereo-blind fingerprint is unfixable by training; a model that has the tokens
and doesn't learn them is a data-volume and loss-design problem.

**Finding 7 -- the failure predictor is reference degeneracy, not corpus degeneracy.**
gaucher's corpus is 29.6% stereochemically degenerate and gaucher is the project's
success, because ambroxol has no stereo twins. fabry's is 48.3% *and* migalastat has
three twins. Asking only "does the reference have stereo twins in training?" selects
exactly fabry and nsiad -- the same two the ≥0.95 leak flag caught, derived
independently. Script: `try17_.../reference_stereo_twins.py`.

**Consequence for the ceiling question.** Even handed the answer, neither the model nor
the 5-NN ranks any reference near the top. The limit is the task framing -- one drug
against 1,933 whose scores all come from the same noisy model -- not the training data.
That is direct evidence for the top-K reframing in section 2's open questions.

### Caveats on earlier numbers
- Gaucher's analog real labels are 791/**679**/839, not the 791/791/839 quoted in places
  (those are *predicted*). Analog #2's real 679 is more potent than ambroxol's real 685.
- CF's training file yields **1,450** distinct canonical compounds vs `coverage_report.json`'s
  1,427, so CF's compound count is slightly soft.
- The recorded Fabry root cause ("only 89 real training compounds") is **wrong** — see
  section 7. The diastereomer collapse exists in the base model with zero training
  compounds involved, and try07 showed Gaucher passes at 493. **try17 replaced it with a
  measured mechanism** (Finding 7 in section 13): migalastat sits in a stereochemical
  degeneracy class with three diastereomers labelled 754/925/993 against its own 196,
  and the model regresses to the class even when handed migalastat's own label. Volume
  and degeneracy are separable, and Gaucher has both more data *and* a clean reference.
- `beat_easy` is computed, printed, saved and never used in the original script's verdict —
  which is how Gaucher printed "trust this target adapter for broader DrugBank-wide
  screening" while scoring worse than metformin. try09 sidesteps this by reporting
  enrichment separately; the original script still has the flaw.
