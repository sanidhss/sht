# try17 — unblinded, on the frozen equalized pool

**Jobs 24534036** (GPU array 0-5, 16h) **→ 24534037** (CPU collate, afterany).
The CPU arms — Tanimoto blinded/unblinded and random chance — have already run.

Unlike try16 this arm **retrains**. try16's adapters were trained blind and there is no
way to unblind them after the fact, so the unblinded model arm is a new fine-tune with
every try11 hyperparameter held fixed. The reference drug's presence in training is the
only variable.

## What "unblinded" means here

`train_blind.jsonl` has the reference held out by prep. Unblinding injects it back with
its **own measured label** and the same 5x SMILES augmentation every other compound got.
Nothing else about the data changes.

This is a **ceiling measurement, not a result.** It asks: given the answer in its
training data, can the method reproduce it? A method that still cannot rank the drug well
when the drug's own measurement is in training has a representation problem, not a data
problem.

## Two ways this silently fails, both found by measurement and both fixed

Injecting the reference is not sufficient. Two mechanisms would have re-blinded it while
the run still called itself unblinded:

**1. The scaffold holdout deletes it.** try09's holdout removes every compound sharing a
Bemis–Murcko scaffold with a hard negative. The reference's hard negatives are its close
analogs, so on **fabry and cel the reference's own scaffold is in that set** — the holdout
would have removed the compound just injected:

| target | reference hit by the holdout? |
|---|---|
| cf | no |
| **fabry** | **yes** |
| attr | no |
| **cel** | **yes** |
| mastocytosis | no |
| tyrosinemia | no |

The reference is now exempted from the holdout when `UNBLIND=1`. Hard negatives stay held
out, and this try reports no hard-negative result anyway.

**2. The scaffold split puts it in validation.** The validation split is by scaffold
group, so the reference can land in validation rather than training — trained-on-nothing,
for that seed. Measured across the 3 seeds:

| target | seeds where the reference fell into validation |
|---|---|
| cf | 1 of 3 |
| **fabry** | **2 of 3** |
| attr | 0 of 3 |
| cel | 0 of 3 |
| mastocytosis | 0 of 3 |
| tyrosinemia | 1 of 3 |

4 of 18 seed-runs. The reference is now pinned into the training split.

**Without both fixes, "unblinded" would have been false on half the targets.** The script
also exits 6 rather than reporting an unblinded number if the reference is not in the
training pool, so this fails loudly rather than silently.

## CPU results, already in

### Tanimoto 5-NN, blinded vs unblinded, and random chance

Rank among the 1,933 approved drugs. Lower is better; random chance is 50%
(verified empirically over 20,000 trials: mean 49.90%, expected rank 967).

| target | drug | real nM | blinded | unblinded | max sim | |
|---|---|---|---|---|---|---|
| mastocytosis | midostaurin | 57.2 | 0.57% | 0.72% | 0.692 | |
| cel | imatinib | 84.6 | 17.80% | 19.35% | 0.942 | near-trivial |
| tyrosinemia | nitisinone | 37.0 | 18.42% | **8.02%** | 0.633 | |
| attr | tafamidis | 838.7 | 57.32% | **24.93%** | 0.435 | |
| cf | lumacaftor | 1293.0 | 71.03% | 71.08% | 0.575 | |
| fabry | migalastat | 40.4 | 85.83% | 65.39% | **1.000** | **TRIVIAL** |
| gaucher | ambroxol | 10979.1 | not in pool | not in pool | 0.192 | clean |
| nsiad | tolvaptan | 3.4 | not in pool | not in pool | **1.000** | **TRIVIAL** |

### Finding 1 — unblinding does not let a 5-NN ace the task

The expected result was rank ≈ 1: the reference is found at Tanimoto 1.000 and reads its
own label back. It does not happen. On cf, cel and mastocytosis unblinding changes
nothing (71.03→71.08, 17.80→19.35, 0.57→0.72); on fabry it stays bad.

Two reasons, both structural:

- **k = 5 averaging dilutes the exact match.** The self-match carries weight 1.0 against
  four neighbours summing to ~2.0, so the prediction is pulled two-thirds of the way
  toward the neighbourhood mean. Label recovery, blinded → unblinded: gaucher 37→42,
  cf 43→44, cel 51→55, mastocytosis 102→96, attr 251→162, tyrosinemia 151→95,
  fabry 600→506, nsiad 147→115. Only attr, tyrosinemia and nsiad improve materially.
- **The rank is set by the pool's scores, not the reference's.** Even a perfect prediction
  of 584 for lumacaftor ranks 1,373rd if the method predicts 1,372 other approved drugs as
  more potent.

### Finding 2 — Morgan-2 cannot see what distinguishes migalastat or tolvaptan

fabry's five nearest actives, unblinded, with similarities and labels:

```
(1.000, 925)  (1.000, 754)  (1.000, 993)  (1.000, 196 <- migalastat itself)  (0.857, 630)
```

**Four neighbours at similarity exactly 1.000.** Morgan-2 is stereo-blind, so migalastat's
three diastereomers are *identical* to it in this representation while their real labels
are 925, 754 and 993 against migalastat's 196. The unblinded prediction is 702 against a
true 196.

nsiad is the same: two neighbours at 1.000, labels 695 and 291.

This is the definitive explanation of why Fabry was never solvable by a fingerprint
method, and it is a representation failure, not a data failure. No amount of data fixes a
descriptor that cannot distinguish the molecules. It also means the ≥0.95 leak flag is
firing on genuine stereochemical degeneracy rather than on a duplicate record.

### Finding 3 — the rank metric is confounded with absolute potency

Three reference drugs are **weak binders**: ambroxol 10,979 nM, lumacaftor 1,293 nM,
tafamidis 839 nM. In a potency ranking of 1,933 drugs a *correct* prediction places them
mid-pack or low. Their poor ranks are partly the right answer.

This affects every enrichment number in this project, not just try17. Where the reference
is weak, read `abs_label_error`, not the rank. The CSV carries both.

It also reframes the thesis question. "Rank the chaperone above other drugs" presumes the
chaperone is a potent binder. For Gaucher — the project's one success — ambroxol binds at
11 µM, so ranking it top is arguably rewarding a *wrong* prediction.

## Scope

Six targets, not eight. gaucher and nsiad cannot be ranked on this pool because ambroxol
and tolvaptan are absent from it by canonical structure (try16's README has the detail;
nothing was substituted). That limitation is about the pool, not about blinding — their
blinded/unblinded label recovery is reported above and in the CSV.

## No hard-negative result

`beats_hard` is absent from the scripts and the outputs. try14 established the selection
is broken on 3 of 4 new targets — it picks salts, tautomers and stereo-unannotated copies
of the reference, and on mastocytosis negatives genuinely more potent than midostaurin, so
a correct model must fail. Carried forward from try16 for the same reason.

## Verification before submitting

- Pool sha256 re-verified in both scripts; mismatch exits 2.
- Holdout exemption and split pinning tested independently in RDKit, results in the two
  tables above.
- `sys.exit` was used four times with no `import sys` — caught by an import audit before
  submission, which would have crashed every array task at its first guard.
- Import audit clean: no unused imports (`MaxMinPicker` removed with the decoy arm;
  `build_decoys` and `enrichment` deleted rather than left dead).
- Collate dry-run produces a valid CSV and SUMMARY.md with the GPU arm absent.
- **`DRY_RUN=1` run of the submitted script itself**, all six targets, exit 0: reference
  injected with the correct label and 5 lines everywhere, `reference in training? True`
  everywhere, holdout exemption firing on exactly fabry and cel, pool sha256 verified and
  the reference located in the pool on every target. This checks the real code path, not
  the independent RDKit replication used for the two tables above.

### One thing the dry-run surfaced

fabry's scaffold holdout removes **18 of 90 compounds (20%)**, against 0.2-3.4% on every
other target:

| target | compounds | removed by holdout | trainable |
|---|---|---|---|
| cf | 1451 | 26 (1.8%) | 1425 |
| fabry | 90 | **18 (20.0%)** | **72** |
| attr | 494 | 17 (3.4%) | 477 |
| cel | 1502 | 18 (1.2%) | 1484 |
| mastocytosis | 1502 | 3 (0.2%) | 1499 |
| tyrosinemia | 180 | 3 (1.7%) | 177 |

This is inherent to fabry: 90 compounds that largely share migalastat's iminosugar
scaffold, so holding out the hard negatives' scaffold takes a fifth of the data with it.
It is not a try17 regression -- try11 and try12 did the same -- but fabry trains on 72
compounds and its unblinded result will be the noisiest of the six. Read it with the
seed spread, not as a point estimate.

## Scheduling: re-submitted as 18 preempt chunks (25-11-2026)

The original submission (`24534036`, one array of 6 tasks x 3 seeds, 16h, `gpuA100x4`)
was cancelled and replaced:

```
24536392  try17_large   9 tasks  cf, cel, mastocytosis x 3 seeds   16h
24536393  try17_small   9 tasks  fabry, attr, tyrosinemia x 3 seeds 6h
24536394  try17_B_collate                          afterany on both
          -p gpuA40x4-preempt,gpuA100x4-preempt    --requeue
```

One array task per **(target, seed)**. Driven by a hard deadline of 12:00 on 27-11-2026.

### What the scheduler actually rewards here, measured

Start estimates from `sbatch --test-only`, which costs nothing and queues nothing:

| time limit | gpuA100x4 | + A40 + H200 |
|---|---|---|
| 1h | Dec 4 01:10 | Dec 4 02:23 |
| 2h | Dec 4 01:41 | Dec 4 01:41 |
| 6h | Dec 4 01:41 | Dec 4 01:41 |
| 16h | Dec 4 01:41 | Dec 4 01:41 |

**For a zero-age job, the time limit and the partition list change nothing.** Priority
is the binding constraint -- a fresh job sits behind ~2,600 pending jobs and cannot win
a reservation at any size. Splitting for backfill alone buys nothing.

**For an AGED job the opposite is true.** try16 (`24440722`, queued since 23-11, priority
2156) had its limit cut 8h -> 2h in place with `scontrol update`, and its start estimate
moved **26-11 15:48 -> 25-11 19:54, nearly 20 hours earlier**. Backfill engages once a
job has the priority to be considered at all. The lesson is the pairing, not the limit:
*shorten aged jobs in place; never resubmit them.*

### Partition choice, and two traps

| partition | free GPUs | pending | fresh-job estimate |
|---|---|---|---|
| **gpuA40x4-preempt** | 5 | 525 | **Nov 26 13:09** |
| gpuA100x4-preempt | 6 | 736 | Nov 27 03:48 |
| gpuA100x4 | 6 | 2596 | Dec 4 01:41 |
| gpuH200x8 | 9 | 690 | **2027-01-17** |
| full | 21 | **0** | **not permitted** |

- **gpuH200x8 is a trap.** Most free GPUs, best free/pending ratio, newest hardware --
  and nearly two months out. Free-GPU count is the wrong metric; those GPUs are held by
  reservations. Excluded.
- **`full` is a trap.** 21 free GPUs and zero pending because
  `AllowAccounts=bbka-delta-gpu,bbka-delta-cpu` -- another project's partition. Not ours.
- Both preempt partitions are listed so SLURM takes whichever frees first.
  `PreemptMode=REQUEUE`, `GraceTime=300`, `PreemptExemptTime=10min`: a preempted job is
  requeued, not killed, but **restarts from scratch**. That, not backfill, is the real
  reason for fine chunks -- a 4h chunk is far likelier to complete between preemptions
  than a 16h one.

### Time limits are sized for A40, not A100

Per-(target, seed) chunk times measured on A100 were 3h13-3h49 (large) and 1h17-1h29
(small). A40 runs ~696 GB/s against A100's ~2039 GB/s, and single-sequence
autoregressive generation is memory-bandwidth bound, so A40 may be **~3x slower** --
up to ~11h30m for a large chunk. Limits are 16h/6h accordingly. This costs nothing:
the limit was measured not to affect the start estimate on these partitions.

**There is no empirical A40 number for this workload.** The only historical A40 job
(`tx_score`, 41-47 min) was almost entirely model load. The 3x figure is a
bandwidth-ratio argument, not a measurement, and it is the largest uncertainty here.

Verified runnable on A40: `torch 2.14.0+cu130` lists `sm_75, sm_80, sm_86, sm_90,
sm_100, sm_120`, so sm_86 is covered; the trainer and scorer both run **batch size 1**,
so 48 GB is ample.

### Code change the chunking required

Three tasks for one target now run **concurrently**, so the per-target
`step_stopping_summary.json` would have been a write race with the last writer silently
dropping two seeds. Each seed now writes
`step_stopping_summary_seed<N>.json`, and `collate_unblinded.py` merges the shards
(falling back to the single-file name if a 3-seeds-in-one-job run is ever used).

### Deadline risk, recorded honestly

Runway 45.5h; estimated start 26-11 13:09, leaving ~23h of compute. The large chunks fit
only if they start near the estimate and are not preempted late. The **small array is the
safe deliverable**; cf, cel and mastocytosis may not land by 12:00 on 27-11.

Two fallbacks, neither applied:
1. Cut the large targets to 1 seed (3 chunks, not 9). Near-guarantees delivery but loses
   the seed-variance estimate -- which has mattered on every target so far, with spreads
   up to 48 percentile points.
2. Batch the pool scoring. The scorer generates one prompt at a time; batching 16-32
   would cut that phase several-fold. Rejected under this deadline: left-padding affects
   per-position logits, so it risks the `digit_exp` readout and would break strict
   comparability with try16. It is the right fix for the next run.

### Preempt was a dead end — measured, 27-11-2026

The 25-11 decision to move both arrays to `gpuA40x4-preempt,gpuA100x4-preempt` was wrong,
and the cost was 44 hours of queue age for zero progress.

Measured at 10:56 on 27-11, after 44h pending:

| partition          | running | pending |
|--------------------|---------|---------|
| gpuA40x4           | 314     | 1863    |
| gpuA40x4-preempt   | **0**   | 532     |
| gpuA100x4          | 262     | 2922    |
| gpuA100x4-preempt  | **0**   | 711     |

Cluster-wide `sacct` since 20-11 on `gpuA40x4-preempt`: 755 CANCELLED, 127 PENDING,
**zero COMPLETED, zero RUNNING** — for any user, not just this account. Over 30 days the
partition does complete jobs (179), so it is not broken; it is starved. The preempt
partitions only get nodes that the standing partitions leave idle, and with 1863 + 2922
jobs queued on the standing partitions there are no idle nodes to backfill into.

The reasoning that put the jobs there — "preempt partitions allocated ~8 days faster in
historical `sacct`" — came from a window when the standing queues were shallow. Queue
depth, not partition identity, is what decides this. Check `running` on the target
partition before choosing it; a partition with 0 running jobs is not fast, it is starved.

The counter-evidence was visible the same morning: `txgnn_t26_B` was taking fresh
`gpuA40x4` (standing, non-preempt) allocations every 8–15 minutes with a 4h time limit,
while try17 sat unscheduled on preempt with no start estimate at all.

**Recovery, and what it cost.** Both arrays moved back in place:

    scontrol update jobid=24536392 partition=gpuA40x4,gpuA100x4
    scontrol update jobid=24536393 partition=gpuA40x4,gpuA100x4

`scontrol update` was used rather than cancel-and-resubmit specifically to keep the
accrued age. **It did not work.** Priority went 2293 -> 981, with the AGE factor dropping
1319 -> 0 and staying there across scheduler passes, even though `scontrol show job` still
reports the original `AccrueTime=2026-11-25T14:34:04`. Slurm restarts priority accrual when
a pending job's partition is modified; the displayed `AccrueTime` is not what the age factor
is computed from. There is no way to change a pending job's partition and keep its age.

So the real cost of the preempt decision is the full 44h, not the switch.

### Deadline outcome

The 12:00 27-11 deadline was missed. At 11:00 the arrays held priority 981 against 1863
queued jobs on `gpuA40x4`, with no start estimate. The model-unblinded arm is the only
missing piece: `results_unblinded_pool_v1.csv` already carries the Tanimoto blinded and
unblinded arms, the empirical random-chance baseline, and the try16 blinded model numbers.
Its `model_unblinded` rows read `MISSING: unblinded task not finished`.

Fallback 1 from the section above (cut the large targets to 1 seed) is the lever that is
still unused, and is now the fastest route to a complete table.

## Result — complete, 28-11-2026

All 18 GPU tasks COMPLETED on the standing `gpuA40x4` partition (started 27-11 12:23,
last finished 28-11 08:04); collate `24536394` ran 28-11 08:04. Outputs in
`/work/hdd/bisa/sshah21/results/txgemma_lora_orphan/try17_unblinded/`
(`SUMMARY.md`, `results_unblinded_pool_v1.csv`).

Percentile of the reference among the 1,933-drug pool, `digit_exp`, mean of 3 seeds.
Lower is better; random chance 49.90%.

| target | drug | real nM | model blind | model unblind | kNN blind | kNN unblind |
|---|---|---|---|---|---|---|
| cf | lumacaftor | 1293.0 | 38.89% | 41.40% | 71.03% | 71.08% |
| fabry | migalastat | 40.4 | 33.79% | 32.92% | 85.83% | 65.39% |
| attr | tafamidis | 838.7 | 68.62% | 23.44% | 57.32% | 24.93% |
| cel | imatinib | 84.6 | 10.28% | 26.64% | 17.80% | 19.35% |
| mastocytosis | midostaurin | 57.2 | 63.34% | 36.99% | 0.57% | 0.72% |
| tyrosinemia | nitisinone | 37.0 | 48.77% | 9.85% | 18.42% | 8.02% |

gaucher and nsiad have no model row: their references are absent from the pool by
canonical structure. **Reporting bug to fix:** the collate writes their model rows as
`MISSING: try16 task not finished`, which is wrong — the Tanimoto arms for the same two
targets correctly say `reference absent from pool_v1`. The number is not missing, it is
out of scope. Cosmetic, but it reads as an incomplete run.

### Finding 4 — no blind→unblind difference survives seed noise, on any target

This is the result, and it supersedes any per-target reading of the table above.

Paired by seed, n=3, `digit_exp`, step-stopping path. Negative = unblinding helped:

| target | per-seed Δ percentile | mean | sd | p<0.05? |
|---|---|---|---|---|
| cf | +35.4, +10.9, −38.7 | +2.5 | 37.7 | no |
| fabry | +30.5, −22.6, +9.6 | +5.8 | 26.7 | no |
| attr | −24.7, −40.5, −70.4 | −45.2 | 23.2 | no |
| cel | +13.7, +6.8, +28.6 | +16.4 | 11.2 | no |
| mastocytosis | −31.0, −2.4, −45.6 | −26.3 | 22.0 | no |
| tyrosinemia | +2.1, −55.7, −63.1 | −38.9 | 35.7 | no |

**Nothing reaches significance** (|t| > 4.30 required at n=3; the largest is attr at
3.37). attr's −45.2 and tyrosinemia's −38.9 look like large effects and are not
distinguishable from noise at three seeds.

The reason is the within-arm spread, which is as large as the effect being measured:

| target | blind spread | unblind spread |
|---|---|---|
| cf | 14.54–58.35 (43.8) | 19.66–54.63 (35.0) |
| fabry | 15.21–44.70 (29.5) | 22.09–45.68 (23.6) |
| attr | 63.94–76.77 (12.8) | 6.42–40.40 (34.0) |
| cel | 7.50–12.21 (4.7) | 18.99–36.11 (17.1) |
| mastocytosis | 47.08–73.67 (26.6) | 16.04–71.29 (55.3) |
| tyrosinemia | 17.85–70.10 (52.3) | 2.64–19.92 (17.3) |

Spreads of 35–55 percentile points on a metric whose whole range is 100. **Every
single-seed percentile in this project, try16's included, should be read as a draw from
a distribution this wide, not as a measurement.** cel is the only target stable enough
(blind spread 4.7) for a 3-seed mean to carry much.

The practical consequence: 3 seeds cannot run this comparison. Detecting a 20-point shift
against sd ≈ 30 needs roughly 20 seeds per arm.

### Finding 5 — absolute label recovery is the metric that works

Rank is confounded with potency (Finding 3) *and* drowning in seed noise (Finding 4).
`abs_label_error` is neither. For the unblinded arm it answers the ceiling question
directly: the model was shown this compound's exact label — can it reproduce it?

| target | true | predicted per seed | mean abs err | sd |
|---|---|---|---|---|
| cf | 584 | 519, 606, 544 | 42 | 45 |
| cel | 441 | 527, 553, 528 | 95 | 15 |
| attr | 552 | 711, 684, 632 | 124 | 40 |
| mastocytosis | 410 | 454, 560, 603 | 129 | 77 |
| tyrosinemia | 234 | 504, 235, 383 | 140 | 135 |
| **fabry** | **196** | **621, 549, 569** | **384** | **38** |

On a 0–1000 scale cf recovers its own label to ±42. **fabry misses by 384 — and does so
consistently (sd 38), which is worse than missing noisily.** The model converges
confidently on the wrong answer for a compound whose correct answer is in its training
data five times over.

### Finding 6 — fabry's failure is a *learning* failure, not an input-representation one

Finding 2 showed Morgan-2 cannot distinguish migalastat from its diastereomers, because
the fingerprint is stereo-blind. The obvious inference — "the representation can't see
it" — **does not transfer to the language model, and the data says so.**

From `reference_stereo_twins.py` (this folder), run against the prepped data:

- fabry's training SMILES **do carry stereochemistry**: 220 of 445 records contain an
  `@` descriptor, and the reference is `OC[C@H]1NC[C@H](O)[C@@H](O)[C@H]1O`. The
  information TxGemma needs is present in its input, in tokens it reads.
- fabry's 89 unique stereo-aware compounds collapse to **46** with stereochemistry
  stripped — 48.3% degenerate. Seven stereo-stripped structures carry conflicting labels.
- migalastat's own class is one of them: `OCC1NCC(O)C(O)C1O` appears in
  `train_blind.jsonl` with labels **754, 925, 993**, and under `UNBLIND=1` migalastat's
  **196** is injected alongside them.

So the unblinded model sees four molecules differing *only* in `@` placement, labelled
196/754/925/993, and predicts 580 ± 38 for the one labelled 196 — regressing toward the
class instead of reproducing the label it was handed. It has the stereo tokens and does
not learn to use them from 72 trainable compounds.

That is a stronger and more actionable claim than Finding 2's. A fingerprint that cannot
represent stereochemistry is unfixable by training; a model that can represent it but
doesn't learn it is a data-volume and loss-design problem.

### Finding 7 — corpus degeneracy does not predict failure; reference degeneracy does

The tempting metric is the corpus-wide degeneracy rate. It is the wrong one:

| target | corpus degeneracy | reference has stereo twins? | outcome |
|---|---|---|---|
| **gaucher** | **29.6%** | **no (clean)** | **project's success** |
| nsiad | 24.5% | **yes** — twin at 695 vs 291 | TRIVIAL-flagged |
| cf | 20.3% | no | mid |
| attr | 12.0% | no | mid |
| **fabry** | **48.3%** | **yes** — 3 twins | **worst** |
| cel | 0.0% | no | best blind |
| mastocytosis | 0.1% | no | mid |
| tyrosinemia | 0.0% | no | best unblind |

gaucher's corpus is nearly a third degenerate and gaucher works, because ambroxol itself
sits in no degeneracy class (max sim 0.192). **The predictor is whether the reference is
in a conflicted class, and it selects exactly the two TRIVIAL-flagged targets, fabry and
nsiad — the same two the ≥0.95 leak flag caught, derived independently.**

This retires the explanation carried since the project's start. Fabry's problem was
recorded as a data-volume gap (89 compounds against gaucher's 1,208). Volume is real but
it is not the mechanism: gaucher has 13.5x the data *and* a clean reference, and those
two things are separable. The mechanism is that migalastat's nearest training neighbours
are three molecules indistinguishable from it without stereochemistry, labelled 3.8–5.1x
higher.

### Scheduling postscript — the A40 slowdown was overestimated

The largest flagged uncertainty above was the unmeasured "A40 may be ~3x slower"
bandwidth argument. Now measured:

| chunk | A100 (measured earlier) | A40 (this run) | ratio |
|---|---|---|---|
| large | 3h13–3h49 | 4h32–5h54 | **~1.4–1.5x** |
| small | 1h17–1h29 | 0h48–1h00 | ~1.0x or better |

**~1.5x, not 3x.** The memory-bandwidth ratio (2039/696 ≈ 2.9) badly overestimates the
end-to-end slowdown, because the run is not purely bandwidth-bound generation — model
load, tokenization and the training phase dilute it. The 16h/6h limits were ~3x oversized.
A hardware spec ratio is an upper bound on a slowdown, not an estimate of it.

The run that finally worked went to the **standing** `gpuA40x4`, confirming the 27-11
diagnosis: the preempt partitions were starved, and the recovery — moving back to
standing, at the cost of all accrued age — was right even though it cost the deadline.

## What this try changes

1. **Seed count, everywhere.** 3 seeds cannot resolve the differences this project
   reports. Either raise it to ~20 or stop reporting single-arm percentile comparisons
   as findings. This applies retroactively to try16.
2. **Report `abs_label_error` as primary**, percentile as secondary. It is immune to both
   the potency confound and most of the seed noise.
3. **Fabry's root cause is reclassified** from data volume to reference stereochemical
   degeneracy — measured, not inferred, and it cleanly separates gaucher from fabry.
4. **The ceiling is low, and it is not a data problem.** Given the answer in training the
   method still cannot rank any reference near the top. With Finding 1 (the same is true
   of the 5-NN), the limit is the task framing — ranking one drug against 1,933 whose
   scores all come from the same noisy model — not the training data. This is direct
   evidence for the top-K reframing already recorded as an open question.
5. The planned RDKit descriptor phase now has a specific, measurable target: 3D/steric
   descriptors are exactly what separates migalastat from its diastereomers, and
   `reference_stereo_twins.py` says which targets would benefit (fabry, nsiad) and which
   would not (the other six). That is a testable prediction, not a hope.
