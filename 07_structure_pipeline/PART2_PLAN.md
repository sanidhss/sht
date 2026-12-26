# Part 2 — a path to a defensible structural verdict

**Status: proposal, 16-12-2026.** Nothing here has been run. This document re-scopes the
Part 2 slide (Thesis_PPT slide 9) against what Part 1 actually established, what is
installed on this machine, and what the remaining allocation can pay for.

> **Read `ROUTER_PIPELINE.md` first.** The thesis deliverable is a *router* — given a
> rare disease, decide which model is appropriate **before** generating candidates. This
> document is no longer the main claim. It is the **orthogonal evidence layer**
> (`ROUTER_PIPELINE.md` §7, claim C3): that the router's picks are biochemically real
> rather than rank-metric artifacts.
>
> Two consequences for everything below:
> - Wherever this file says "which model is best," read "whether the routed arm's
>   candidates are structurally enriched over the arms the router rejected."
> - Scope stays at 4–5 targets. The structural layer validates the router; it does not
>   need to cover the ~250-disease evaluation set.
>
> The §7a stereochemistry probe *gains* force under the router framing: TxGemma-predict
> scores migalastat and all three diastereomers identically, and Morgan-2 fingerprints
> are stereo-blind, so the Tanimoto arm fails identically. Both routable chemistry arms
> share a blind spot that physics resolves.

---

## 1. The three problems with Part 2 as currently drafted

### 1.1 The GPU arithmetic does not work, and more hours do not fix it

Allocation as of 16-12-2026:

| account | balance | deposited |
|---|---|---|
| `bisa-delta-gpu` | **762 h** | 1500 h |
| `bisa-delta-cpu` | 19,709 h | 20,000 h |
| available via NSF ACCESS | **+1,938 h** | — |
| **GPU total available** | **~2,700 h** | — |

**The extra 1,938 h does not reinstate the slide-9 plan.** Full-pool Boltz-2 across six
targets is ~1,160 GPU-h *at the kernel-accelerated rate we cannot currently reach*
(§1.2), and with the pure-torch fallback it is materially more. Together with the AF3
stage it still does not fit, and §8 argues it should not be bought even if it did.

The slide proposes Boltz-2 over 1,933 drugs × 3 seeds, then AF3 on 200 drugs × 3 seeds ×
6 diseases. Costed against the one real timing we have (job 24502365: AF3, 128-residue
protein + aspirin, 1 seed, 5 samples, 73.6 s inference, 12:50 wall):

| stage as drafted | runs | optimistic rate | GPU-h |
|---|---|---|---|
| Boltz-2, full pool, 1 target | 1,933 × 3 = 5,799 | 2 min | ~193 |
| Boltz-2, full pool, 6 targets | 34,794 | 2 min | **~1,160** |
| AF3, 200 × 3 seeds × 6 targets | 3,600 | 6 min | **~360** |

That is ~1,500 GPU-h against 762 available, and the 6 min/fold figure only holds for the
small targets. It is not a tuning problem; the plan has to change shape.

**The asymmetry is the lever.** CPU hours are 26× more plentiful than GPU hours and are
barely touched. ProLIF, PyRosetta relax, InterfaceAnalyzer and MM-GBSA are all CPU work.
Every decision below pushes work off the GPU and onto the CPU allocation.

### 1.2 Two of the five tools do not currently run

- **Boltz-2 smoke test FAILED** (job 24502364, 24-11-2026):
  `ModuleNotFoundError: No module named 'cuequivariance_torch'`, raised from
  `boltz/model/layers/triangular_mult.py:22` and also reachable at
  `triangular_attention/primitives.py:201`. The env has Boltz-2 2.2.1 and torch
  2.15.0+cu132 but not the CUDA-kernel package those paths import. The `07` README
  still records this job as pending rather than failed.

  **Resolved 16-12-2026 by running with `--no_kernels`** (`smoke/smoke_boltz.sb`,
  job 25420144). Not a workaround to revisit casually: the pure-python
  `cuequivariance-torch` wheel resolves cleanly, but the actual CUDA kernels live in
  `cuequivariance-ops-torch`, which is **not on PyPI** — it ships from NVIDIA's own
  index with wheels built per torch ABI, and none target torch 2.15. Installing it
  risks a working 6.3 G env for an unmeasured speedup. Disabling is complete, not
  partial: `pairformer.py` gates on `use_cuequiv_mul or use_kernels`, and both
  `use_cuequiv_*` flags default to False and are never set True anywhere in the
  installed package. Results are unchanged; speed and memory are not.

  **Budget consequence:** every Boltz-2 figure below assumes the pure-torch path.
  Measure the real rate in Stage 0e before committing to any wide Boltz-2 stage —
  if the penalty is large, revisiting the kernel install (in a *cloned* env, never
  in place) becomes worth the risk.
- **MM-GBSA has no implementation installed.** `envs/structprep` has OpenMM 8.6.1,
  PDBFixer, MDAnalysis, ProLIF, PyRosetta, RDKit, OpenBabel — and no AmberTools, no
  `parmed`, no `openff-toolkit`, no `openmmforcefields`, no `gmx_MMPBSA`. There is
  currently no route from a complex to a ΔG_bind. OpenMM can do implicit-solvent
  single points, but ligand parameterisation (GAFF2 or OpenFF) is missing entirely.

AF3 is the only one of the five proven working end to end.

### 1.3 The open question on the slide — *"on what merit do we filter or discriminate here?"* — is the whole thesis

This is the right question and it does not have a tool-shaped answer. ipTM, PAE,
Rosetta `dG_separated`, a ProLIF contact count and an MM-GBSA ΔG are five numbers with
no shared scale, no per-target calibration, and no established threshold for "this
pairing is biochemically plausible." Picking a cutoff after seeing how the models' drugs
score is precisely the error that voided seven results in Part 1.

**The merit has to be derived from a control set before any model prediction is scored.**
Sections 4 and 5 are how.

---

## 2. What Part 1 actually licenses Part 2 to ask

The thesis question on slide 2 — does an interaction profile distinguish valid complexes
from spurious ones, and does that profile differ between graph- and transformer-predicted
candidates — is still the right question. But Part 1's verdict ("neither model wins; each
has a preferred data regime") means Part 2 should **not** be a tiebreaker for "best
model." Run that way it has one likely outcome: both arms' top-50 score indistinguishably,
and the chapter says nothing.

Part 1 pinned down two *specific, mechanistic* failures. Each makes a falsifiable
structural prediction, and that is where a real result lives.

| Part 1 finding | evidence | structural prediction for Part 2 |
|---|---|---|
| **TxGNN ranks by disease category, not disease.** Tafamidis is 8th under the Fabry model, 155th under TTR's own. Fabry/Gaucher rankings correlate 0.957. | 03/try17, try25 | TxGNN's top-50 should be enriched in *right therapeutic class, wrong pocket* — good drug-likeness, poor interface complementarity against the actual target. Structure should **recover the specificity TxGNN lost**, and say so most loudly on exactly the cells that failed the Part 1 specificity control. |
| **TxGemma-predict is stereochemistry-blind.** Zero-shot greedy returns 331 for migalastat *and all three diastereomers*, identical, against real labels 196/925/754/993. Base-model property, not a data artifact. | 01/try13 | The structural chain should separate stereoisomers that TxGemma cannot. If ProLIF/Rosetta/MM-GBSA resolve migalastat from its diastereomers, that is a clean statement of what physics adds that the transformer cannot represent. |

Reframed Part 2 question, which is answerable within budget:

> **Does in-silico interface physics agree with, refine, or contradict each architecture's
> shortlist — and does the pattern of agreement track each architecture's documented
> input-data dependence?**

That survives a null result. "Structure cannot tell the arms apart" is itself a finding,
and given the Part 1 record it is a plausible one that should be reportable rather than
embarrassing.

---

## 3. Stage 0 — unblock, cost, and decide the receptor policy

Cheap, and everything downstream is blocked on it.

**0a. Fix Boltz-2. — DONE 16-12-2026.** `smoke/smoke_boltz.sb` now passes `--no_kernels`
and prints its own wall time; job 25420144. Reasoning and the rejected install route are
in §1.2. Update the `07` README, which still reports job 24502364 as pending rather than
failed.

**0b. Build an MM-GBSA route.** Decision required, two options:
- *OpenMM-native*: add `openff-toolkit` + `openmmforcefields`, parameterise the ligand
  with OpenFF/GAFF2, score with implicit solvent (OBC2/GBn2). Stays in the existing env,
  no new licence, Python-native.
- *AmberTools*: `conda install ambertools`, use `antechamber`/`tleap`/`MMPBSA.py`. The
  better-trodden route and the one reviewers expect; ~3 GB and a second toolchain.

Recommend AmberTools for defensibility, with the explicit note that MM-GBSA entropy terms
are omitted (standard practice) so the output is an interaction enthalpy proxy, not a
free energy. **Write that caveat down before the numbers exist**, not after.

**0c. Receptor policy — do not fold what has already been solved.**

The eleven FASTA files in `/projects/bisa/sshah21/` are full-length UniProt sequences.
Several are hopeless as AF3 inputs and all of them are the wrong input:

| target | UniProt | length | note |
|---|---|---|---|
| RYR1 | P21817 | **5,038** | functional unit is a homotetramer, ~20,000 residues. Full-length AF3 is not possible. Dantrolene binds the N-terminal domain; truncate (~1–600) against the published cryo-EM models. |
| CFTR | P13569 | 1,480 | lumacaftor site is in TMD1; cryo-EM structures exist. |
| ABL1 | P00519 | 1,130 | only the kinase domain matters for imatinib (1IEP/2HYY). |
| PDGFRA | P16234 | 1,089 | kinase domain only. |
| KIT | P10721 | 976 | kinase domain only (6GQJ etc.). |
| GBA1 | P04062 | 536 | — |
| PAH | P00439 | 452 | regulatory + catalytic; sapropterin site is catalytic. |
| GLA | P06280 | 429 | homodimer; migalastat complex solved (3GXT). |
| HPD | P32754 | 393 | nitisinone complex solved. |
| AVPR2 | P30518 | 371 | GPCR, 7TM — hardest class to model well. |
| TTR | P02766 | 147 | homotetramer, tafamidis at the dimer–dimer interface (3TCT). Cheapest target by far. |

Two rules, both of which save GPU hours *and* improve accuracy:

1. **Use the experimental structure as receptor wherever one exists.** Re-predicting a
   crystallised protein with AF3 spends GPU hours to obtain a worse receptor.
2. **Define the binding site explicitly and use the right oligomeric state.** TTR's site
   does not exist in a monomer. GLA's does not exist outside the dimer. Folding a monomer
   and then docking into it produces a confident, meaningless answer.

**0d. Cache MSAs per target, not per complex.** The MSA depends only on the protein. It
is a one-time CPU cost per target reused across every ligand — the single largest free
saving available, and not reflected in the slide's arithmetic.

**0e. Measure before committing.** Run one complex per candidate target at its real size
and oligomeric state, 1 seed, and record wall time. Every number in section 6 is an
estimate; replace them with measurements before submitting anything large.

---

## 4. Stage 1 — the ground-truth panel (the control, run first)

For every target where the reference drug has an experimental holo structure, run the
**entire** chain on the crystal complex and on the AF3/Boltz-2 re-prediction of it.

Known or near-certain holo structures: GLA+migalastat, TTR+tafamidis, ABL1+imatinib,
KIT+midostaurin, HPD+nitisinone, PAH+sapropterin, CFTR+lumacaftor (cryo-EM),
RYR1+dantrolene (cryo-EM, NTD). Verify each against the PDB before relying on it.

This answers, before a single model prediction is touched:

- **Pose accuracy** — ligand RMSD of the predicted pose to the crystal pose. If AF3
  cannot reproduce a pose you already know, its confidence on a pose you don't know is
  uninterpretable.
- **Metric sanity** — what do ipTM, PAE, `dG_separated`, dSASA, ProLIF fingerprint and
  MM-GBSA read on a complex that is definitely real?
- **Crystal-vs-predicted sensitivity** — how much does each downstream number move when
  the receptor is predicted rather than solved? A metric that swings wildly between the
  two cannot carry weight in Stage 3.

This is also the honest answer to slide 4's "comparison to crystal" box, which is
currently listed as a takeaway without a mechanism behind it.

---

## 5. Stage 2 — decoy calibration: where the filter criterion comes from

A score means nothing without a null. Build one per target.

**5a. Property-matched decoys.** From the frozen 1,933-drug pool (sha256 `9d89c3ce…`),
select **~200** decoys per target (see §8.1 — this is the highest-value use of the extra
ACCESS hours, because the Stage 2 AUROC *is* the filter criterion and its CI at n=75 is
too wide to separate a weak metric from a useless one) matched to the reference drug on
MW, cLogP, formal charge,
rotatable bonds and HBD/HBA, while being topologically dissimilar (Tanimoto < 0.3).
DUD-E / DeepCoy methodology. Matching is not optional: MM-GBSA and buried-surface terms
correlate strongly with molecular size, so unmatched decoys produce an enrichment that is
really a molecular-weight readout. Part 1 already paid for this lesson twice — the
500-unrelated-decoy pool (01/try15, 31 percentile points) and the hard negatives that
turned out to be salts of the answer (01/try14).

**5b. Run the full chain on reference + decoys.** Now every metric has a per-target null
distribution, and you can ask of each one: *does it rank the known drug above matched
decoys?* Report per-metric AUROC / BEDROC(α=20).

**5c. Keep only metrics that pass.** Any metric that cannot separate the known answer
from matched decoys on the control panel is dropped before Stage 3, with the number
reported. This is the merit criterion slide 9 asks for — derived, not asserted. Expect
casualties: MM-GBSA rank correlation across diverse chemotypes is typically weak, and
AF3 ipTM for small-molecule ligands is not well calibrated for binder/non-binder calls.
Finding that out on the control panel costs little; finding it out after Stage 3 costs
the chapter.

**5d. Fit the composite under leave-one-target-out.** Combine the surviving metrics with
something simple and defensible — a rank-sum, or logistic regression on z-scores within
target. Weights fitted on all targets *except* the one being scored. Same LOTO discipline
as `02_txgemma_chat`'s leave-one-target-out folds, and for the same reason.

**5e. Pre-register.** Before Stage 3 runs, commit
`07_structure_pipeline/PREREGISTRATION.md`: the metric list, the thresholds from 5c, the
composite from 5d, the hypothesis table from section 2, and what each outcome would mean.
Dated and in git history. Given that every headline in Part 1 was overturned by a control
set up in advance, this is likely the single most valuable artifact Part 2 produces, and
it is defensible at the defense in a way a post-hoc threshold never is.

---

## 6. Stage 3 — blind application to the model shortlists

Only now does a model prediction get scored.

**6a. Target selection — five, not six.** Chosen on evidence, not convenience. The first
four are committed; CFTR is conditional on Stage 1 (§8.1):

| target | disease | why it earns a slot |
|---|---|---|
| **TTR** (147 aa) | ATTR amyloidosis | Cheapest by a wide margin, crystal available, and **both** models failed it in Part 1. The negative-control target: if the structural chain also says nothing, that is informative; if it finds tafamidis, structure adds something both architectures missed. |
| **RYR1** (NTD) | malignant hyperthermia | The one unambiguous Part 1 result (dantrolene 11/1,933, 458+ under every other disease). Must be in: if structure *disagrees* with the project's only clean win, that needs reporting. |
| **GLA** | Fabry | Carries the stereochemistry probe (7a), the void-result post-mortem, and the TxGNN category-leakage case. |
| **KIT** *or* **ABL1** | mastocytosis / CEL | The documented "approved drug is not the best binder" case — midostaurin 57.2 nM vs staurosporine 14.7 nM. Tests whether the structural chain reproduces that inversion, which it should, and which is a useful limit on what any affinity-like score can mean. |

| **CFTR** (1,480 aa) | cystic fibrosis | **Conditional.** Added back on the NSF ACCESS hours, but only once Stage 1 shows the chain holds at this size with a cryo-EM receptor. If Stage 1 pose accuracy is poor here, drop it rather than spend Stage 2 on it. |

AVPR2 stays deferred: a 7TM GPCR is the hardest modelling problem in the set, and the
failure mode is a confident wrong structure rather than an expensive one — a budget
increase does not address that. Gaucher is dropped from Part 2 regardless — ambroxol is
not in the frozen pool, so its arm comparison is not well-formed
(`06_equalized_pool/try01`).

**6b. Shortlist composition — 200 per target, four arms of 50.** Changed from the slide:

| arm | n | note |
|---|---|---|
| TxGNN top-50 | 50 | from the try25 equalized-pool ranking |
| TxGemma-predict top-50 | 50 | from the try16 equalized-pool ranking |
| **Tanimoto 5-NN top-50** | 50 | **added.** It beat both models on two diseases in Part 1 and put the right drug 11th on mastocytosis while both models sat at chance. If structure cannot distinguish it from the AI arms, that is the headline. |
| property-matched random | 50 | the null arm; drawn from the pool, matched as in 5a |

The slide's "50 from Boltz?" arm is dropped — Boltz-2 is the scoring instrument here, so
letting it also pick candidates makes it both judge and nominator. Overlaps between arms
are scored once and credited to every arm that nominated them, with the overlap counts
reported (arm agreement is itself a result).

**6c. Blind it.** The scoring scripts must not know which arm a ligand came from. Emit a
shuffled ID map, score, unseal only at analysis. Part 1 has the machinery; reuse the
pattern.

**6d. Primary readout is enrichment over the matched-random arm, not raw arm means.**
The arms have different chemotype distributions by construction, so comparing their mean
composite scores measures chemistry, not model quality. Report per arm: fraction above
the Stage 2 threshold, enrichment ratio vs the random arm with a bootstrap CI, and
BEDROC. And — given 01/try17's finding that 3 seeds could not resolve 35–55-point
differences — **state the resolvable effect size up front** and report CIs on everything.
This is why the extra ACCESS hours go to seeds and decoys rather than targets (§8.1): a
power calculation done now, from Stage 1's observed seed spread, should set the seed count
before Stage 3 runs. If 5 seeds still cannot resolve the effect being claimed, that is
worth knowing before the hours are spent, and it belongs in the pre-registration.

---

## 7. Stage 4 — the mechanism experiments

Small, cheap, mostly CPU, and the most likely source of a thesis-level claim. Run these
even if Stage 3 returns a null.

**7a. The stereochemistry probe.** Migalastat + its 3 diastereomers against GLA;
nitisinone + its 2 enol tautomers against HPD; staurosporine ± stereo annotation against
KIT. TxGemma-predict assigns these *identical* scores (01/try13). Does the structural
chain separate them, and which component does the separating — ProLIF H-bond pattern,
Rosetta `dG_separated`, or MM-GBSA? Four to eight complexes per target. This is the
cleanest available statement of what physics contributes that the transformer cannot
represent, and the real labels (196/925/754/993 for the Fabry set) give it ground truth.

**7b. The category-vs-disease probe.** Take the drugs TxGNN's Fabry model ranked in its
top 50 that actually belong to other diseases — tafamidis at 8, and the rest of the
cross-disease contamination documented in 03/try25 — and score them structurally against
GLA. If the interface chain rejects them, Part 1's specificity failure gets a *physical
explanation* rather than just a ranking table. That is a substantially stronger chapter
than "structure agrees with the better model."

**7c. The circularity control — run this before trusting any Boltz-2 number.**
Boltz-2's affinity head is trained on public bioactivity data (ChEMBL/BindingDB-derived);
TxGemma-predict's task family draws on the same sources. If they overlap materially, then
**Boltz-2 cannot serve as independent validation of the TxGemma arm** — the two are
related measurements, and agreement between them is not evidence.

Test it directly: compute Spearman between Boltz-2 predicted affinity and
TxGemma-predict's log-IC50 across the 200-drug shortlists, and separately quantify
training-set overlap for these specific targets. Report the correlation whatever it is,
and if it is high, demote Boltz-2 from "validator" to "second transformer-based estimate"
in the figure and the text. This is exactly the class of error Part 1's record is built
around; catching it preemptively is on-brand and costs one afternoon of CPU.

---

## 8. Budget

Re-costed as a funnel, with the expensive stages narrow and everything possible on CPU.

### 8.1 What the extra 1,938 h should and should not buy

The instinct with ~2,700 h is to restore the slide-9 scope: six targets, full-pool
Boltz-2. **That is the wrong purchase, and Part 1 is the evidence.**

Compute was never this project's binding constraint. Measurement validity was. Eight
separate headline results were retracted, every one of them caught by a control rather
than by eye, and the most recent failure is specifically a *power* failure: 01/try17
found that **3 seeds cannot measure anything here** — within-arm seed spreads of 35–55
percentile points, as large as the differences being reported, leaving no blind-vs-unblind
difference significant on any of six targets. Those runs consumed ~45 GPU-h and produced
no resolvable answer. Buying more targets at 3 seeds reproduces that outcome at larger
scale.

So the extra hours go to **statistical power and control breadth**, not scope:

| spend | from → to | why |
|---|---|---|
| **AF3 seeds** | 3 → **5** | Directly attacks the try17 failure. Seed variance is the documented killer; the composite's CI is what the verdict rests on. |
| **Boltz-2 seeds at the gate** | 1 → **3** | Lets the gate report a mean with a spread rather than a single draw, so borderline ligands aren't admitted or dropped by luck. |
| **Decoys per target** | 75 → **200** | The Stage 2 AUROC *is* the filter criterion. At n=75 its CI is wide enough that a weak metric and a useless one are indistinguishable. This is the single highest-value extra spend. |
| **Targets** | 4 → **5** | Restore CFTR only, and only after Stage 1 shows the pipeline holds at 1,480 residues. AVPR2 (7TM GPCR) stays deferred on modelling difficulty, not cost. |
| **Full-pool Boltz-2 on TTR** | considered, **dropped** | Affordable (~390 h) but poor information per hour — §8.3. Those hours are worth more to the router's labelling run. |
| **AF3 in decoy calibration** | **dropped** | Boltz-2's affinity head is the right instrument for ranking decoys and ~3× cheaper. AF3 stays where pose geometry is used. |

Everything that remains unspent stays unspent. A reserve is not waste when Stage 0e may
reveal AF3 on a GLA dimer or an RYR1 NTD tetramer costs several times the estimate.

**The ceiling on this document is now ~1,025 GPU-h, not ~2,015.** `ROUTER_PIPELINE.md`
is the thesis; this is claim C3, and it should cost what C3 is worth.

### 8.2 The funnel

| stage | GPU-h | CPU-h |
|---|---|---|
| 0 — unblock, env, timing probes | ~15 | ~30 |
| 1 — ground-truth panel (5 targets × AF3 + Boltz-2, 5 seeds) | ~90 | ~300 |
| 2 — decoy calibration (5 × 200 decoys, **Boltz-2 only**, 3 seeds) | ~150 | ~2,400 |
| 3 — shortlists: Boltz-2 200 × 5 targets × 3 seeds as the gate | ~260 | — |
| 3 — AF3 on the ~40/target that pass the gate, 5 seeds | ~130 | — |
| 3 — ProLIF + Rosetta relax + InterfaceAnalyzer + MM-GBSA, all complexes | — | ~5,000 |
| 4 — mechanism probes | ~40 | ~400 |
| **subtotal** | **~685** | **~8,100** |
| contingency (~50%, inflated for the pure-torch Boltz path) | ~340 | — |
| **total** | **~1,025** | **~8,100** |

Against ~2,700 GPU-h and 19,709 CPU-h — **~60% of GPU held in reserve.**

### Two cuts, made because the router is the thesis

`ROUTER_PIPELINE.md` is the main claim; this document supports **C3** only. It should
cost what C3 is worth, not what the tools can absorb.

- **Stage 5 — full-pool Boltz-2 on TTR: cut entirely (−390 GPU-h).** It was the largest
  discretionary line, and it was always the weakest: TTR is the one target where *both*
  models failed in Part 1, and 03/try26 found hereditary and wild-type ATTR carry no
  tafamidis edge in 0/10 models. A strong result there would have been interesting; a
  weak one is uninformative. Paying ~390 h for a coin-flip of an outcome is not a good
  trade against a 98-family router that needs its own labelling budget. The §7c
  circularity control survives on the 200-drug shortlists, which is all it needs.
- **Stage 2 — drop AF3 from calibration, use Boltz-2 alone (−270 GPU-h).** AF3's cost is
  justified where pose geometry feeds Rosetta/ProLIF/MM-GBSA, i.e. the final shortlist.
  For ranking 200 decoys against a known binder, Boltz-2's affinity head is the right
  instrument and ~3× cheaper. AF3 stays in Stage 1 (where predicted pose is checked
  against crystal) and Stage 3 (where the geometry is used).

The reserve is not slack: Stage 0e may show AF3 on a GLA dimer or an RYR1 NTD tetramer
costs several times the estimate, and **every Boltz-2 line assumes the `--no_kernels`
pure-torch path at a rate nobody has measured** (§1.2). If those come in cheap, Stage 5
is the obvious thing to reinstate.

### 8.3 Full-pool Boltz-2 on TTR — considered and dropped

At 147 residues TTR is ~10× cheaper per complex than anything else in the set, so
1,933 × 3 seeds is reachable (~390 GPU-h at the pure-torch rate), and it would make
Boltz-2 a fourth pool-wide ranker comparable to Part 1's three arms.

**Dropped anyway.** TTR is the one target where *both* models failed in Part 1, and
03/try26 found hereditary and wild-type ATTR carry no tafamidis edge in 0/10 models. A
strong Boltz-2 result there would be interesting; a weak one is close to uninformative —
so the expected information per GPU-hour is poor, and those hours are worth more to the
router's labelling run. The §7c circularity control survives on the 200-drug shortlists,
which is all it requires.

Reinstate only if Stage 0e timings come in well under estimate.

### 8.4 Still-deliberate cuts from the slide

- **No full-pool Boltz-2 at all.** The six-target version is ~1,160 h kernel-accelerated
  and more without, which crowds out Stage 2 — and Stage 2 is where the filter criterion
  comes from. The single-target version is dropped for the separate reason in §8.3.
  Pool-wide ranking is what Part 1 already did with three independent methods.
- **Six diseases → five.** AVPR2 stays deferred because a 7TM GPCR is a modelling
  problem, not a budget problem, and a bad structure produces a confident bad answer.

---

## 9. Order of work

1. **Stage 0** — fix Boltz-2; choose and install an MM-GBSA route; pull experimental
   structures; define binding sites and oligomeric states; cache MSAs; measure real
   per-target wall times. *Nothing large is submitted until 0e produces numbers.*
2. **Stage 1** — ground-truth panel. Gate: if predicted-pose ligand RMSD to crystal is
   poor across the panel, stop and reconsider before spending anything on Stage 2.
3. **Stage 2** — decoy calibration, metric selection, LOTO composite.
4. **Pre-register** (5e). Commit before Stage 3 runs.
5. **Stage 3** — blinded shortlist scoring.
6. **Stage 4** — mechanism probes. Can run in parallel with 3; they share no inputs.
7. **Write-up** — including the honest-record table that Part 1's README already models,
   extended with whatever Part 2 catches.

Stages 1, 2 and 4 are all defensible chapters on their own. If the allocation runs out
before Stage 3, the thesis still has a result: a calibrated structural pipeline with
measured per-metric discrimination on known complexes, plus a direct demonstration of
what physics resolves that the transformer cannot.

---

## 10. What a verdict can honestly look like

Given Part 1 found no winner, Part 2 should be written to support a **conditional**
verdict rather than a ranking. The shape to aim for:

> For targets with a defined small-molecule pocket and an available experimental
> structure, interface physics discriminates the known drug from property-matched decoys
> at [measured AUROC], and applied blind to model shortlists it enriches
> [arm] by [factor] over matched random while leaving [arm] at the null. The pattern
> tracks each architecture's input dependence: TxGNN's shortlists carry [category-level /
> pocket-level] signal, TxGemma-predict's carry [target-level] signal but fail
> stereochemical discrimination that the physical chain resolves, and the Tanimoto
> baseline [does / does not] separate from either.

Every bracket is filled by a measurement that is specified *before* it is taken. That is
what makes it a verdict rather than another number that a later control retracts.

---

## 11. Open decisions needed before Stage 0 closes

1. **MM-GBSA route** — AmberTools (recommended) or OpenMM + OpenFF.
2. **Fourth target** — KIT (mastocytosis, midostaurin) or ABL1 (CEL, imatinib). KIT is
   smaller and carries the potency-inversion story; ABL1 has the better-characterised
   crystal structures.
3. **RYR1 truncation boundary** — which construct, against which cryo-EM model.
4. **Whether Gaucher re-enters** via a curated `pool_v2` with an ambroxol override. For
   Part 2 the recommendation is still no, and the ACCESS hours do not change it: the
   objection is that the pool mismatch makes the arm comparison ill-defined, which is a
   validity problem, not a budget one. GBA1 structural data is good; that is not enough.
5. **Whether the Part 1 comparison figure** (deliberately kept off the repo) should gain
   a structural panel, and whether that panel stays off the repo too.
6. **Seed count, set by power calculation rather than by habit.** §8.1 proposes 5 AF3
   seeds and 3 Boltz-2 seeds, but those are guesses until Stage 1 produces an observed
   seed spread. Compute the resolvable effect size from Stage 1 and fix the seed counts in
   the pre-registration. 01/try17 is the cautionary case: three seeds, ~45 GPU-h, and no
   difference resolvable on any of six targets.
7. **Whether to reinstate full-pool Boltz-2 on TTR** (§8.3, ~390 GPU-h), dropped on
   expected information per hour rather than on affordability. Only if Stage 0e timings
   come in well under estimate *and* the router's labelling run is already funded.
