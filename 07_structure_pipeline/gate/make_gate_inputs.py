"""Generate the AF3 + Boltz-2 inputs for the Part 2 recapitulation gate.

Single source of truth for the three systems. Run it, commit the generated inputs,
then the .sb jobs just consume them -- so the exact input that ran is in git and the
compute job needs no network to build it.

WHY 3S5Y AND NOT 3GXT FOR MIGALASTAT
------------------------------------
PART2_INSTRUCTIONS names 3GXT as the Fabry holo structure "(migalastat)". It is not.
3GXT's deposited ligand is CCD `NOJ` = 1-deoxynojirimycin, and the deposited
COORDINATES confirm it: stereo perceived from 3GXT's own atoms gives InChIKey
LXBIFEVIBLOUGU-JGWLITMVSA-N, which is DNJ. Migalastat (1-deoxyGALACTOnojirimycin) is
LXBIFEVIBLOUGU-DPYQTVNSSA-N -- the C4 epimer. The entry TITLE says
"1-deoxygalactonijirimycin" [sic], but the title is the outlier: chem-comp and
coordinates agree with each other.

The real GLA+migalastat co-crystals are 3S5Y (2.10 A) and 3TV8 (2.64 A). 3S5Y is used
here -- it is also better resolved than 3GXT.

3GXT is KEPT, not discarded. Its construct sequence is byte-identical to 3S5Y's, so the
pair differs ONLY in ligand stereochemistry. That is an experimental controlled pair for
the stereochemistry hypothesis: two diastereomers, same receptor, same crystal form --
and DNJ is itself one of the diastereomers the Part 1 fingerprint could not separate.

SIMPLIFICATIONS, STATED UP FRONT
--------------------------------
- N-glycans (NAG) are omitted. The iminosugar sites are not glycosylated; modelling
  glycans would add failure surface to a gate.
- GLA is folded as the homodimer (PDB assembly 1, 2x398 = 796 aa).
- GBA1 is folded as a MONOMER (497 aa). 3GXF's deposited assembly is tetrameric, but
  that is the crystal form; GBA1 is monomeric in solution and 4x497 = 1988 aa would
  breach the plan's own "< ~1,200 aa per predicted system" tractability gate.
- No Boltz affinity block. This gate asks whether the STRUCTURE is recapitulated;
  affinity is extra failure surface here and can be turned on for the ranking runs.
"""
import json, os, textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "inputs")

GLA = ("LDNGLARTPTMGWLHWERFMCNLDCQEEPDSCISEKLFMEMAELMVSEGWKDAGYEYLCIDDCWMAPQRDSEGRLQADPQRFPHGIRQ"
       "LANYVHSKGLKLGIYADVGNKTCAGFPGSFGYYDIDAQTFADWGVDLLKFDGCYCDSLENLADGYKHMSLALNRTGRSIVYSCEWPLY"
       "MWPFQKPNYTEIRQYCNHWRNFADIDDSWKSIKSILDWTSFNQERIVDVAGPGGWNDPDMLVIGNFGLSWNQQVTQMALWAIMAAPLF"
       "MSNDLRHISPQAKALLQDKDVIAINQDPLGKQGYQLRQGDNFEVWERPLSGLAWAVAMINRQEIGGPRSYTIAVASLGKGVACNPACF"
       "ITQLLPVKRKLGFYEWTSRLRSHINPTGTVLLQLENTMQMSLKDLL")

GBA1 = ("ARPCIPKSFGYSSVVCVCNATYCDSFDPPTFPALGTFSRYESTRSGRRMELSMGPIQANHTGTGLLLTLQPEQKFQKVKGFGGAMTDA"
        "AALNILALSPPAQNLLLKSYFSEEGIGYNIIRVPMASCDFSIRTYTYADTPDDFQLHNFSLPEEDTKLKIPLIHRALQLAQRPVSLLA"
        "SPWTSPTWLKTNGAVNGKGSLKGQPGDIYHQTWARYFVKFLDAYAEHKLQFWAVTAENEPSAGLLSGYPFQCLGFTPEHQRDFIARDL"
        "GPTLANSTHHNVRLLMLDDQRLLLPHWAKVVLTDPEAAKYVHGIAVHWYLDFLAPAKATLGETHRLFPNTMLFASEACVGSKFWEQSV"
        "RLGSWDRGMQYSHSIITNLLYHVVGWTDWNLALNPEGGPNWVRNFVDSPIIVDITKDTFYKQPMFYHLGHFSKFIPEGSQRVGLVASQ"
        "KNDLDAVALMHPDGSAVVVVLNRSSKDVPLTIKDPAVGFLETISPGYSIHTYLWHRQ")

SYSTEMS = [
    dict(key="gla_dgj",  pdb="3S5Y", res=2.105, seq=GLA,  nchain=2, ccd="DGJ",
         ligand="migalastat (1-deoxygalactonojirimycin)",
         inchikey="LXBIFEVIBLOUGU-DPYQTVNSSA-N",
         role="Fabry reference -- the migalastat fingerprint the stereochemistry test needs"),
    dict(key="gla_noj",  pdb="3GXT", res=2.7,   seq=GLA,  nchain=2, ccd="NOJ",
         ligand="1-deoxynojirimycin (C4 epimer of migalastat)",
         inchikey="LXBIFEVIBLOUGU-JGWLITMVSA-N",
         role="controlled stereochemical pair with 3S5Y -- identical construct, epimeric ligand"),
    dict(key="gba1_ifm", pdb="3GXF", res=2.4,   seq=GBA1, nchain=1, ccd="IFM",
         ligand="isofagomine",
         inchikey="QPYJXFZUIJOGNX-HSUXUTPPSA-N",
         role="Gaucher reference -- required by the AF3 gate"),
]

CH = "ABCDEFGH"


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = []
    for s in SYSTEMS:
        n = s["nchain"]
        prot_ids = list(CH[:n])
        lig_ids = list(CH[n:n + n])  # one ligand copy per protein chain

        # ---- AF3 ----------------------------------------------------------
        # ccdCodes, not smiles: the CCD entry IS the deposited chemistry, so the
        # stereocentre cannot be lost in a SMILES round-trip. That matters more here
        # than anywhere else in this project.
        af3 = {
            "name": s["key"],
            "modelSeeds": [1],
            "sequences": [
                {"protein": {"id": prot_ids, "sequence": s["seq"]}},
                {"ligand": {"id": lig_ids, "ccdCodes": [s["ccd"]]}},
            ],
            "dialect": "alphafold3",
            "version": 1,
        }
        with open(os.path.join(OUT, f"{s['key']}_af3.json"), "w") as f:
            json.dump(af3, f, indent=2)
            f.write("\n")

        # ---- Boltz-2 ------------------------------------------------------
        # No `msa: empty` -- the job passes --use_msa_server, per the Part 2 plan.
        ids_p = "[" + ", ".join(prot_ids) + "]" if n > 1 else prot_ids[0]
        ids_l = "[" + ", ".join(lig_ids) + "]" if n > 1 else lig_ids[0]
        yaml = textwrap.dedent(f"""\
            # {s['key']}: {s['pdb']} ({s['res']} A) -- {s['ligand']}
            # {s['role']}
            # Ligand given as CCD {s['ccd']} ({s['inchikey']}), not SMILES, so the
            # stereochemistry is the deposited one by construction.
            version: 1
            sequences:
              - protein:
                  id: {ids_p}
                  sequence: {s['seq']}
              - ligand:
                  id: {ids_l}
                  ccd: {s['ccd']}
            """)
        with open(os.path.join(OUT, f"{s['key']}_boltz.yaml"), "w") as f:
            f.write(yaml)

        manifest.append(dict(key=s["key"], pdb=s["pdb"], resolution_A=s["res"],
                             ligand_ccd=s["ccd"], ligand=s["ligand"],
                             ligand_inchikey=s["inchikey"], role=s["role"],
                             protein_chains=n, protein_len=len(s["seq"]),
                             total_residues=n * len(s["seq"]),
                             ligand_copies=len(lig_ids)))
        print(f"  {s['key']:10s} {s['pdb']}  {n}x{len(s['seq'])}={n*len(s['seq'])} aa  "
              f"+ {len(lig_ids)}x {s['ccd']}")

    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"\nwrote {len(SYSTEMS)*2 + 1} files to {OUT}")


if __name__ == "__main__":
    main()
