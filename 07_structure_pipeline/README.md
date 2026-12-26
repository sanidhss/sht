# 07_structure_pipeline — does the drug physically fit?

## In plain terms

Projects 01-03 are statistical: they rank drugs without ever modelling the physical
object. This half of the thesis asks the complementary question — if you predict the
three-dimensional shape of the protein with the drug attached, does the pairing make
physical sense, and how strongly do the two hold together?

The chain: predict the structure, check the prediction is good enough to use, prepare the
drug molecule, then measure the contact between the two.

**The recapitulation gate is queued** (25-12-2026: AF3 `25667657`, Boltz-2 `25667660`)
— see `gate/README.md`. Until it returns, this folder only proves each tool installs and
runs on this machine.

> ⚠ **`3GXT` is not a migalastat complex.** Its deposited coordinates are
> 1-deoxynojirimycin — the C4 epimer — despite the entry title. The real GLA+migalastat
> co-crystal is **`3S5Y`** (2.10 Å). This corrects `PART2_INSTRUCTIONS.md`; the full
> evidence is in `gate/README.md`. 3GXT is kept as a controlled stereochemical pair,
> since its construct is byte-identical to 3S5Y's.

## The pipeline

Installs and verifies the four tools in the pipeline diagram:

```
Boltz-2 / AF3  →  mmCIF + confidence JSON
       ↓  (QC gate here, before any prep)
   LIGAND PREP  →  protonated SDF + receptor PDB      ← shared
       ↓                              ↓
  molfile_to_params            ProLIF fingerprint
       ↓
  PyRosetta pose → relax → InterfaceAnalyzer
```

**Scope of this folder: installation + smoke tests only.** The QC gate and the pipeline
glue are not written yet. What exists here proves each tool runs on this machine and
that the ligand-prep chain connects end to end.

### Verification status — re-checked 25-12-2026

All five tools the Part 2 plan depends on are installed and have each produced their own
output on this machine. Re-verified from scratch rather than read off this file.

| tool | role in the pipeline | evidence |
|---|---|---|
| **AF3** 3.0.2 | structure prediction | job `24502365` COMPLETED 12:50, 24-11; container `/taiga/.../alphafold3_x86_302.sif`, DBs + weights resolve, zstd magic verified on `af3_parameters.bin.zst` |
| **Boltz-2** 2.2.1 | structure + affinity | job `25420144` COMPLETED 42:43, 17-12, with `--no_kernels`; CLI + torch 2.15.0 import clean |
| **PyRosetta** 2026.47 | relax + InterfaceAnalyzer | `smoke_structprep.py` ALL PASS; `smoke_molfile_to_params.py` ALL PASS (SDF → `.params` → pose scored) |
| **ProLIF** 2.2.3 | interaction fingerprints | `smoke_structprep.py`: 21 interactions on 1 frame |
| **MM-GBSA** (AmberTools 26.0) | ΔG_bind proxy | `smoke_mmgbsa.py` ALL PASS — **new 25-12**, see below; this was the only component never driven to a number |

Nothing needed installing. The gap was **verification**: MM-GBSA had binaries recorded as
present since 17-12 but no demonstrated output, so `smoke/smoke_mmgbsa.py` was written to
close it — and it found two silent bugs in the process.

## What is installed where

| component | location | notes |
|---|---|---|
| `structprep` env | `/work/hdd/bisa/sshah21/envs/structprep` | py3.11, RDKit 2026.09.2, OpenBabel 3.2.1, MDAnalysis 2.11.0, ProLIF 2.2.3, PyRosetta 2026.47, OpenMM 8.6.1/PDBFixer, gemmi, **AmberTools 26.0 + parmed 4.3.1 (MM-GBSA)**, zstandard |
| `boltz2` env | `/work/hdd/bisa/sshah21/envs/boltz2` (6.3 G) | py3.11, Boltz-2 2.2.1, torch 2.15.0+cu132 |
| Boltz-2 weights | `/work/hdd/bisa/sshah21/boltz_cache` (7.6 G) | `boltz2_conf.ckpt`, `boltz2_aff.ckpt`, CCD `mols/` |
| AF3 container + DBs | `module load alphafold/3.0.2` | NCSA-provided, on `/taiga` — does **not** count against your quota |
| AF3 weights | `/work/hdd/bisa/sshah21/af3_models/af3_parameters.bin.zst` (974 M) | yours, from DeepMind |
| `molfile_to_params.py` | `/work/hdd/bisa/sshah21/external/rosetta_tools` | vendored — **not** in the PyRosetta wheel |

Two envs on purpose: Boltz-2's torch stack and the prep/analysis stack have no reason to
share a solver, and PyRosetta is CPU-only.

### MM-GBSA — AmberTools, installed 17-12-2026

Until 17-12-2026 there was **no route from a complex to a ΔG_bind on this machine.**
`structprep` had OpenMM 8.6.1 and PDBFixer and nothing else needed: no AmberTools, no
`parmed`, no `openff-toolkit`, no `openmmforcefields`, no `gmx_MMPBSA`. OpenMM alone can
compute implicit-solvent single points, but ligand parameterisation (GAFF2 or OpenFF) was
missing entirely, so the ligand topology could not be built. The thesis plan had listed
MM-GBSA as a pipeline tool throughout; it did not exist here.

**Resolved: `ambertools-26.0` (+ `parmed-4.3.1`) installed into `structprep`** from
conda-forge. Binaries verified present: `antechamber`, `tleap`, `parmchk2`, `MMPBSA.py`,
`sander`, `cpptraj`.

Chosen over the OpenMM-native route (`openff-toolkit` + `openmmforcefields`, OBC2/GBn2)
because it is the better-trodden path and the one reviewers expect.

**Installed in place rather than in a new env, on the strength of a dry run.** The solve
was additive — AmberTools and `parmed` as NEW packages, **nothing downgraded or
superseded**. The project's usual reason for splitting envs (conflicting solves, as with
the Boltz-2 torch stack) did not apply.

> ⚠ **One change worth remembering: `_openmp_mutex` 4.5-20_gnu → 4.5-8_kmp_llvm.** The
> OpenMP runtime switched from GNU to LLVM/Intel. This is a routine conda swap, but
> `structprep` runs PyRosetta and OpenMM, both threaded, and mixing OpenMP runtimes in one
> process can cause crashes or thread oversubscription. If PyRosetta or OpenMM starts
> behaving oddly — hangs, segfaults, wrong thread counts — **this is the first suspect**,
> and the fallback is to move AmberTools into its own `mmgbsa` env.
>
> `smoke/smoke_structprep.py` was re-run immediately after the install for exactly this
> reason. Re-run it after any further change to this env.

**Caveat to carry into the write-up:** entropy terms are conventionally omitted in
MM-GBSA, so the output is an interaction-enthalpy proxy, not a free energy. State this
before the numbers exist, not after.

#### Verified end to end 25-12-2026 — `smoke/smoke_mmgbsa.py`

The 17-12 install recorded the **binaries as present**. Presence is not proof, and this
folder's own standard is *"generating the file is not proof; loading it is"* — so until
25-12 MM-GBSA was the one pipeline component that had never produced a number. It has
now been driven end to end:

```
[PASS] antechamber   AM1-BCC charges, GAFF2 types -> lig.mol2
[PASS] parmchk2      missing-parameter frcmod written
[PASS] tleap         com/rec/lig prmtop + inpcrd (ff14SB + GAFF2)
[PASS] MMPBSA.py     DELTA TOTAL = -0.12 kcal/mol (igb=5, 1 frame, no entropy term)
                     VDWAALS = -0.75 attractive, internal terms cancel
```

Self-contained — tleap-built 10-mer peptide + aspirin, no PDB download, no network. The
*number* is meaningless (a peptide and an aspirin at 4 A are not a binding event); what is
proven is that the toolchain runs, and that **`_openmp_mutex` 4.5-8_kmp_llvm did not break
anything** — the LLVM/Intel OpenMP swap flagged above is this install's standing risk, and
AmberTools' own `sander` now runs under it alongside a passing `smoke_structprep.py`.

**Two bugs were found by writing this test, both of which pass silently:**

1. **A fixed centroid offset put the ligand *inside* the receptor.** tleap builds peptides
   **extended**, so the centroid sits mid-chain and a 6 A offset landed on the backbone —
   1.39 A closest approach, `VDWAALS +1140`, `DELTA TOTAL +1142 kcal/mol`. The chain ran
   to completion and reported success. The ligand is now walked in by **clearance** (step
   until closest approach ~4 A), which depends on the receptor's actual shape rather than
   on an assumption about where its centroid is.
2. **An unscoped regex read the wrong section of `FINAL.dat`.** The file repeats
   `BOND/ANGLE/DIHED/VDWAALS` in four blocks (Complex, Receptor, Ligand, Differences).
   Taking the first match gave the **Complex** `DIHED 102.57` and failed a run that was
   correct — 67.70 (receptor) + 34.87 (ligand) sum to exactly that, so the true delta was
   0.00. **Always split on `Differences (Complex - Receptor - Ligand)` first.** This one
   matters beyond the smoke test: the QC gate and every downstream parser read this file.

The test gates on physics, not just exit status, so it cannot pass on a nonsense number
again: internal terms must cancel to <1e-3 (proves a genuine single-trajectory setup — if
the three topologies disagree on atom ordering, every number is garbage), `VDWAALS` must
be negative, and `DELTA TOTAL` must fall in (-100, +50) kcal/mol. The clash gate is
exercised as a **negative control** — `MMGBSA_CONTACT=1.4` reproduces bug 1 and must
exit 1:

```bash
python smoke/smoke_mmgbsa.py                      # exit 0
MMGBSA_CONTACT=1.4 python smoke/smoke_mmgbsa.py   # exit 1, clash gate fires
```

## Why PyRosetta needed no license key

RosettaCommons made non-commercial use license-free, so `pyrosetta-installer` pulls the
wheel with no credentials. No `graylab` username/password step.

## `molfile_to_params.py` is not in the PyRosetta wheel

Verified by searching the installed package. It lives in the public
`RosettaCommons/rosetta` repo; `setup/get_rosetta_tools.sh` vendors it plus the five
`rosetta_py` modules it imports.

Because it is downloaded third-party code it lives in its own directory, and callers run
it with `python -s -E`.

> **Do not "fix" this to `python -I`.** Isolated mode implies `-P`/`-E`, which strips
> `PYTHONPATH` *and the script's own directory* — which is exactly where `rosetta_py`
> lives — so `-I` makes the tool unimportable (`No module named 'rosetta_py'`).
> `-s -E` still drops user site-packages and the environment, and since this is a script
> invocation `sys.path[0]` is the script's directory rather than the cwd, so the ligand
> work directory cannot inject a module.

### In-process alternative

PyRosetta also exposes Rosetta's C++ SDF reader directly:
`pyrosetta.rosetta.core.chemical.sdf.MolFileIOReader` + `convert_to_ResidueTypes`.
That skips the subprocess and the on-disk `.params` entirely. For batch work over many
ligands it is likely the better path; `molfile_to_params` is kept as primary because the
diagram specifies it and it is the better-trodden route.

## ⚠ Aromatic bonds in ligand prep — silent correctness bug

RDKit's `Chem.MolToMolFile` defaults to writing a **Kekulé** structure (MDL bond types
1/2 only). Rosetta needs aromatic bonds flagged as **type 4**; without them it types
aromatic rings as alternating single/double — wrong atom types for essentially any
drug-like ligand.

It does not fail. It prints `WARNING: structure contains double bonds but no aromatic
bonds` into stdout and writes a plausible-looking `.params` anyway.

**Always write the SDF with `kekulize=False`:**

```python
Chem.MolToMolFile(mol, "lig.sdf", kekulize=False)   # bond types 1,2,4
# NOT: Chem.MolToMolFile(mol, "lig.sdf")            # bond types 1,2 only
```

`smoke/smoke_molfile_to_params.py` fails if that warning reappears, so this cannot
silently regress.

## Running the smoke tests

```bash
source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
conda activate /work/hdd/bisa/sshah21/envs/structprep
python smoke/smoke_structprep.py          # RDKit, obabel, ProLIF, PyRosetta, IA, m2p
python smoke/smoke_molfile_to_params.py   # SDF -> .params -> reload into PyRosetta
python smoke/smoke_mmgbsa.py              # SMILES -> antechamber -> tleap -> dG

sbatch smoke/smoke_boltz.sb               # GPU
sbatch smoke/smoke_af3.sb                 # GPU
```

### `structprep` — all pass

```
[PASS] rdkit            aspirin embedded, 21 atoms, MW=180.2
[PASS] openbabel        obabel gen3d -> SDF ok
[PASS] prolif           prolif 2.2.3, 21 interactions on 1 frame
[PASS] pyrosetta relax  relaxed 10-mer, score 30.0 -> 1.8
[PASS] InterfaceAnalyzer
[PASS] molfile_to_params
[PASS] sdf in-process   MolFileIOReader + convert_to_ResidueTypes
```

### Ligand-prep chain — all pass

RDKit protonated 3D SDF → `molfile_to_params.py` → `LIG.params` (21 ATOM records) +
`LIG_0001.pdb` → loaded back into PyRosetta via `-extra_res_fa` and scored
(1 residue, 21 atoms, score 1.96). Generating the file is not proof; loading it is.

### AF3 — passes

Job 24502365, 24-11-2026, **COMPLETED** in 12:50 wall. 128-residue protein + aspirin,
1 seed, 5 samples; inference itself took 73.6 s, the rest is container start and the
data pipeline. Outputs (zstd-compressed) under
`/work/hdd/bisa/sshah21/results/structure/af3_smoke/out/`.

### ⚠ Boltz-2 — failed on the default kernel path; fixed with `--no_kernels`

Job 24502364, 24-11-2026, **FAILED** after 12:42, ~20 s into the first batch:

```
File "boltz/model/layers/triangular_mult.py", line 22, in kernel_triangular_mult
    from cuequivariance_torch.primitives.triangle import triangle_multiplicative_update
ModuleNotFoundError: No module named 'cuequivariance_torch'
```

Boltz-2 defaults to `use_kernels=True`, which routes triangular multiplication and
triangular attention (`triangular_attention/primitives.py:201`) through NVIDIA's
cuEquivariance kernels. That package is not in this env.

**Fix: pass `--no_kernels`.** `smoke/smoke_boltz.sb` now does, and prints its own wall
time. **Re-run as job 25420144: COMPLETED in 42:43, 17-12-2026.** Boltz-2 produces
structure, confidence and affinity end to end:

```
confidence_score 0.350   ptm 0.365   iptm 0.385   complex_plddt 0.342
affinity_pred_value 2.659   affinity_probability_binary 0.418
```

The low confidence is expected and not a failure signal: the smoke test runs
`msa: empty` single-sequence mode on an arbitrary 330-residue protein with aspirin.
What it proves is that the pure-torch path runs to completion and writes every output
the QC gate will need.

**Why not install the kernels instead.** The pure-python `cuequivariance-torch` wheel
resolves cleanly (0.14.0; pulls only `cuequivariance` and `opt_einsum`, no torch change —
verified with `pip install --dry-run`). But the CUDA kernels themselves live in
`cuequivariance-ops-torch`, which is **not on PyPI** — it ships from NVIDIA's own index,
and its wheels are built against specific torch ABIs. This env is torch 2.15.0+cu132,
newer than anything those wheels target. Installing it risks a working 6.3 G environment
for a speedup nobody here has measured.

**Disabling is complete, not partial.** `pairformer.py` gates every kernel call on
`use_cuequiv_mul or use_kernels` / `use_cuequiv_attn or use_kernels`, and both
`use_cuequiv_*` flags default to `False` and are never set `True` anywhere in the
installed package. So `--no_kernels` takes the pure-torch implementation everywhere.
**It changes speed and memory, not results.**

Revisit only if timing probes show the penalty is large enough to matter at scale — and
then in a *cloned* env, never in this one.

## AF3 notes

The weights file is **not** named `af3.bin`, and does not need to be. AF3's
`select_model_files()` globs the model dir for `*.bin` / `*.bin.zst` and derives the
model name from whatever it finds — confirmed by reading
`/alphafold3/src/alphafold3/model/params.py` inside the container. It *does* raise
`Multiple models matched` if more than one params file is present, so
`setup/run_af3.sb` rejects that case up front with a readable message.

```bash
sbatch setup/run_af3.sb <fold_input.json> <output_dir>
```

AF3 3.0.2 writes outputs **zstd-compressed** (`.zst`) — the QC gate that reads the
confidence JSON will need to decompress (`zstandard` is installed in `structprep`).

## MSA note

`smoke_boltz.sb` runs single-sequence (`msa: empty`) to stay fast and self-contained.
That is *not* because the nodes lack internet — compute nodes do have outbound HTTPS
(verified 13-11-2026, job 23850441, per `04_setup/build_vllm_env.sb`). Real runs should
drop `msa: empty` and pass `--use_msa_server`.

## Files

```
setup/build_structprep_env.sh   # env A
setup/build_boltz2_env.sh       # env B
setup/get_rosetta_tools.sh      # vendor molfile_to_params.py + rosetta_py
setup/run_af3.sb                # AF3 runner (container + DBs + your weights)
smoke/smoke_structprep.py       # env A, 7 checks
smoke/smoke_molfile_to_params.py# full SDF -> .params -> PyRosetta chain
smoke/smoke_mmgbsa.py           # SMILES -> antechamber -> tleap -> MMPBSA.py -> dG
smoke/smoke_boltz.sb            # GPU
smoke/smoke_af3.sb              # GPU
```

The `.sb` files here deliberately do **not** use the `_lib/new_trial.sh` trial pattern,
following the precedent of `04_setup/build_vllm_env.sb`: these are setup/verification
jobs, not experiments whose exact script version needs preserving. Pipeline runs built
on top of this should use the trial pattern.
