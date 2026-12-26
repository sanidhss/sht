"""Smoke test: full MM-GBSA chain, ligand SMILES -> antechamber -> tleap -> MMPBSA.py -> dG.

AmberTools was installed into `structprep` on 17-12-2026 and the README recorded the
BINARIES as present. Presence is not proof: the folder's own standard is "generating the
file is not proof; loading it is". Nothing had ever driven antechamber/tleap/MMPBSA.py
end to end, so the one pipeline component with no demonstrated output was the one the
thesis plan had listed longest.

Self-contained on purpose -- no PDB download, no network. The receptor is a tleap-built
peptide, the ligand is aspirin. The point is that the TOOLCHAIN produces a dG, not that
this particular number means anything: a peptide and an aspirin placed 6 A apart are not
a binding event.

Single-trajectory MM-GBSA: complex / receptor / ligand topologies all derived from the
same coordinates, one frame, igb=5. Entropy is NOT computed (nmode/qh off), so the output
is an interaction-enthalpy proxy -- the same caveat the README already records for the
real runs.
"""
import os, re, shutil, subprocess, sys, tempfile

SCRATCH = os.environ.get("MMGBSA_SCRATCH", "/work/hdd/bisa/sshah21/results/structure")
# Aspirin: neutral as drawn (COOH protonated), so antechamber -nc 0.
SMILES, RESNAME, NET_CHARGE = "CC(=O)Oc1ccccc1C(=O)O", "LIG", 0
PEPTIDE = "ACE ALA ALA ALA ALA ALA ALA ALA ALA ALA NME"
# Placed by CLEARANCE, not by a fixed centroid offset. tleap builds the peptide
# EXTENDED, so its centroid sits in the middle of a long chain and a fixed offset
# lands on the backbone -- the first version of this test did exactly that, got a
# 1.39 A contact, and reported DELTA TOTAL = +1142 kcal/mol as a pass.
# Overridable so the clash gate itself can be exercised: MMGBSA_CONTACT=1.4 reproduces
# the 1.39 A placement bug this test was first written with, and MUST fail.
CONTACT = float(os.environ.get("MMGBSA_CONTACT", "4.0"))

fails = []


def run(cmd, cwd, what, timeout=900):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        print(f"[FAIL] {what}: exit {p.returncode}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
        fails.append(what)
        return None
    return p


def main():
    for b in ("antechamber", "parmchk2", "tleap", "MMPBSA.py", "sander"):
        if not shutil.which(b):
            print(f"[FAIL] {b} not on PATH")
            fails.append(b)
    if fails:
        return finish()

    os.makedirs(SCRATCH, exist_ok=True)
    work = tempfile.mkdtemp(prefix="mmgbsa_smoke_", dir=SCRATCH)
    print(f"[ok] work dir {work}")

    # ---- 1. ligand 3D ------------------------------------------------------
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(SMILES))
    AllChem.EmbedMolecule(m, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(m)
    # Same kekulize=False discipline as the Rosetta path. antechamber reads MDL bond
    # type 4 fine; writing Kekule here would not fail loudly either.
    Chem.MolToMolFile(m, os.path.join(work, "lig.sdf"), kekulize=False)
    print(f"[ok] rdkit: {RESNAME} embedded, {m.GetNumAtoms()} atoms")

    # ---- 2. antechamber: AM1-BCC charges + GAFF2 atom types ----------------
    if not run(["antechamber", "-i", "lig.sdf", "-fi", "mdl", "-o", "lig.mol2",
                "-fo", "mol2", "-c", "bcc", "-nc", str(NET_CHARGE),
                "-at", "gaff2", "-rn", RESNAME, "-pf", "y"], work, "antechamber"):
        return finish()
    print("[PASS] antechamber: AM1-BCC charges, GAFF2 types -> lig.mol2")

    if not run(["parmchk2", "-i", "lig.mol2", "-f", "mol2",
                "-o", "lig.frcmod", "-s", "gaff2"], work, "parmchk2"):
        return finish()
    print("[PASS] parmchk2: missing-parameter frcmod written")

    # ---- 3. receptor + placement ------------------------------------------
    # tleap builds the peptide extended; aspirin is then shifted off the peptide
    # centroid so the two do not overlap. Overlapping atoms make sander blow up with
    # a vdW catastrophe rather than a usable energy.
    tleap_rec = f"""source leaprc.protein.ff14SB
rec = sequence {{ {PEPTIDE} }}
savepdb rec rec.pdb
quit
"""
    open(os.path.join(work, "rec.leap"), "w").write(tleap_rec)
    if not run(["tleap", "-f", "rec.leap"], work, "tleap(receptor)"):
        return finish()

    mind = place_ligand(work)
    print(f"[ok] ligand placed at {mind:.2f} A closest approach (target {CONTACT} A)")
    # Gate the GEOMETRY before spending sander time on it. Below ~2.5 A any pair of
    # heavy atoms is interpenetrating and the vdW term diverges.
    if mind < 2.5:
        print(f"[FAIL] steric clash: closest approach {mind:.2f} A")
        fails.append("ligand placement")
        return finish()

    # ---- 4. three topologies from ONE set of coordinates -------------------
    # Single-trajectory MM-GBSA requires exactly this: complex, receptor and ligand
    # prmtops whose atom ordering is consistent with the one trajectory supplied.
    tleap_all = f"""source leaprc.protein.ff14SB
source leaprc.gaff2
loadamberparams lig.frcmod
{RESNAME} = loadmol2 lig_placed.mol2
rec = loadpdb rec.pdb
lig = {RESNAME}
com = combine {{ rec lig }}
saveamberparm rec  rec.prmtop rec.inpcrd
saveamberparm lig  lig.prmtop lig.inpcrd
saveamberparm com  com.prmtop com.inpcrd
quit
"""
    open(os.path.join(work, "all.leap"), "w").write(tleap_all)
    p = run(["tleap", "-f", "all.leap"], work, "tleap(topologies)")
    if not p:
        return finish()
    for f in ("com.prmtop", "rec.prmtop", "lig.prmtop", "com.inpcrd"):
        if not os.path.exists(os.path.join(work, f)):
            print(f"[FAIL] tleap did not write {f}")
            fails.append("tleap output")
            return finish()
    print("[PASS] tleap: com/rec/lig prmtop + inpcrd written (ff14SB + GAFF2)")

    # ---- 5. MM-GBSA --------------------------------------------------------
    # igb=5 (Onufriev OBC II), 0.1 M salt. One frame, so this is a single-point
    # interaction enthalpy. No entropy term by design -- see module docstring.
    open(os.path.join(work, "mmgbsa.in"), "w").write(
        "single-frame MM-GBSA smoke test\n"
        "&general\n  startframe=1, endframe=1, interval=1, verbose=2,\n/\n"
        "&gb\n  igb=5, saltcon=0.100,\n/\n")
    p = run(["MMPBSA.py", "-O", "-i", "mmgbsa.in", "-o", "FINAL.dat",
             "-cp", "com.prmtop", "-rp", "rec.prmtop", "-lp", "lig.prmtop",
             "-y", "com.inpcrd"], work, "MMPBSA.py")
    if not p:
        return finish()

    dat = os.path.join(work, "FINAL.dat")
    if not os.path.exists(dat):
        print("[FAIL] MMPBSA.py produced no FINAL.dat")
        fails.append("FINAL.dat")
        return finish()
    full = open(dat).read()
    # Scope to the Differences block. FINAL.dat repeats BOND/ANGLE/DIHED/VDWAALS in
    # four sections (Complex, Receptor, Ligand, Differences); an unscoped regex picks
    # up the COMPLEX value -- which is how this gate first "caught" a DIHED of 102.57
    # that was really 67.70 + 34.87 summing exactly to zero in the delta.
    if "Differences (Complex - Receptor - Ligand)" not in full:
        print("[FAIL] FINAL.dat has no Differences section")
        fails.append("FINAL.dat format")
        return finish()
    text = full.split("Differences (Complex - Receptor - Ligand)", 1)[1]
    mm = re.search(r"DELTA TOTAL\s+(-?\d+\.\d+)", text)
    if not mm:
        print("[FAIL] no 'DELTA TOTAL' in FINAL.dat:\n" + text[-1500:])
        fails.append("dG parse")
        return finish()
    dg = float(mm.group(1))

    # --- physical sanity gates ------------------------------------------------
    # A chain that RUNS is not a chain that is RIGHT. Parse the decomposition and
    # assert the three things that must hold for any correct single-trajectory
    # MM-GBSA, so this test cannot pass on a nonsense number again.
    def term(name):
        m = re.search(rf"^{re.escape(name)}\s+(-?\d+\.\d+)", text, re.M)
        return float(m.group(1)) if m else None

    vdw = term("VDWAALS")
    # 1. Internal terms must cancel EXACTLY. Complex, receptor and ligand come from
    #    one trajectory, so bonded energies subtract to zero. Non-zero here means the
    #    three topologies disagree about atom ordering and every number is garbage.
    internal = [term(t) for t in ("BOND", "ANGLE", "DIHED")]
    if any(v is None or abs(v) > 1e-3 for v in internal):
        print(f"[FAIL] internal terms did not cancel (BOND/ANGLE/DIHED={internal}) "
              "-- topologies are inconsistent, not a single-trajectory setup")
        fails.append("topology consistency")
        return finish()
    # 2. At vdW contact the dispersion term must be ATTRACTIVE.
    if vdw is None or vdw > 0:
        print(f"[FAIL] VDWAALS = {vdw} kcal/mol: repulsive, i.e. the ligand is "
              "clashing rather than contacting")
        fails.append("vdW sign")
        return finish()
    # 3. Magnitude must be in a physically plausible band for a small neutral ligand
    #    against a peptide. +1142 (the clash) and -500 (a collapse) both fail here.
    if not -100.0 < dg < 50.0:
        print(f"[FAIL] DELTA TOTAL = {dg:.2f} kcal/mol is outside any plausible range")
        fails.append("dG magnitude")
        return finish()

    print(f"[PASS] MMPBSA.py: DELTA TOTAL = {dg:.2f} kcal/mol "
          f"(igb=5, 1 frame, no entropy term); VDWAALS = {vdw:.2f} attractive, "
          "internal terms cancel")
    print(f"[ok] FINAL.dat at {dat}")
    finish()


def place_ligand(work):
    """Write lig_placed.mol2 with the ligand walked in to ~CONTACT A of the receptor.

    Returns the achieved closest approach. Starts clear of the receptor bounding box
    and steps inward along +x, stopping at the last offset that still satisfies the
    clearance -- so the result depends on the receptor's actual SHAPE, not on an
    assumption about where its centroid is.
    """
    import math
    rec = [(float(l[30:38]), float(l[38:46]), float(l[46:54]))
           for l in open(os.path.join(work, "rec.pdb"))
           if l.startswith(("ATOM", "HETATM"))]
    ry = sum(a[1] for a in rec) / len(rec)
    rz = sum(a[2] for a in rec) / len(rec)

    lines = open(os.path.join(work, "lig.mol2")).read().splitlines(True)
    s = next(i for i, l in enumerate(lines) if l.startswith("@<TRIPOS>ATOM")) + 1
    e = next(i for i, l in enumerate(lines[s:], s) if l.startswith("@<TRIPOS>"))
    coords = [[float(v) for v in lines[i].split()[2:5]] for i in range(s, e)]
    cx, cy, cz = (sum(c[k] for c in coords) / len(coords) for k in range(3))

    start = max(a[0] for a in rec) + 25.0
    best, bestd = start, None
    x = start
    while x > min(a[0] for a in rec) - 25.0:
        dx, dy, dz = x - cx, ry - cy, rz - cz
        d = min(math.dist(a, (c[0] + dx, c[1] + dy, c[2] + dz))
                for a in rec for c in coords)
        if d < CONTACT:
            break
        best, bestd = x, d
        x -= 0.25
    dx, dy, dz = best - cx, ry - cy, rz - cz

    for i in range(s, e):
        f = lines[i].split()
        f[2], f[3], f[4] = (f"{float(f[2])+dx:.4f}", f"{float(f[3])+dy:.4f}",
                            f"{float(f[4])+dz:.4f}")
        lines[i] = (f"{int(f[0]):7d} {f[1]:<8s}{float(f[2]):10.4f}{float(f[3]):10.4f}"
                    f"{float(f[4]):10.4f} {f[5]:<8s}{int(f[6]):4d} {f[7]:<8s}"
                    f"{float(f[8]):10.6f}\n")
    open(os.path.join(work, "lig_placed.mol2"), "w").writelines(lines)
    return bestd


def finish():
    print("\nRESULT: " + ("ALL PASS" if not fails else "FAILED -> " + ", ".join(fails)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
