#!/usr/bin/env python3
"""
Post-hoc analysis for try17.

Asks two separate questions that are easy to conflate:

  1. How stereochemically degenerate is a target's training corpus overall?
     (unique stereo-aware compounds vs. unique stereo-stripped structures)

  2. Does the REFERENCE DRUG ITSELF sit in a degeneracy class -- i.e. are there
     compounds in training that are identical to it once stereochemistry is
     removed, but carry different labels?

Question 2 is the one that predicts failure. Question 1 does not: gaucher's
corpus is 29.6% degenerate and gaucher is the project's success, because
ambroxol has no stereo twins. fabry's corpus is 48.3% degenerate AND migalastat
has three twins labelled 754/925/993 against its own 196.

Run on the prepped per-target data, not on the pool:
    python3 reference_stereo_twins.py [results_root]
Default root: /work/hdd/bisa/sshah21/results/txgemma_lora_orphan
"""

import collections
import json
import os
import re
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DEFAULT_ROOT = "/work/hdd/bisa/sshah21/results/txgemma_lora_orphan"
TARGETS = ["cf", "fabry", "attr", "cel", "mastocytosis", "tyrosinemia",
           "gaucher", "nsiad"]

SMILES_RE = re.compile(r"Drug SMILES: (\S+)")


def smiles_of(record):
    m = SMILES_RE.search(record["prompt"])
    return m.group(1) if m else None


def canonical(smi):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol else None


def flattened(smi):
    """Canonical SMILES with all stereochemistry removed."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def load(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def corpus_degeneracy(records):
    """Question 1: how much of the corpus collapses when stereo is removed."""
    stereo_aware = collections.defaultdict(set)
    stereo_blind = collections.defaultdict(set)
    for rec in records:
        smi = smiles_of(rec)
        if smi is None:
            continue
        label = int(rec["answer"])
        c, f = canonical(smi), flattened(smi)
        if c:
            stereo_aware[c].add(label)
        if f:
            stereo_blind[f].add(label)
    conflicts = {k: v for k, v in stereo_blind.items() if len(v) > 1}
    pct = 100.0 * (1 - len(stereo_blind) / len(stereo_aware)) if stereo_aware else 0.0
    spread = max((max(v) - min(v) for v in conflicts.values()), default=0)
    return len(stereo_aware), len(stereo_blind), pct, len(conflicts), spread


def reference_twins(records, ref_smiles):
    """Question 2: training compounds identical to the reference modulo stereo."""
    ref_flat = flattened(ref_smiles)
    twins = collections.defaultdict(set)
    for rec in records:
        smi = smiles_of(rec)
        if smi is None or flattened(smi) != ref_flat:
            continue
        twins[canonical(smi)].add(int(rec["answer"]))
    return twins


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ROOT

    print("Q1 -- corpus-wide stereochemical degeneracy "
          "(does NOT predict failure)\n")
    print(f"{'target':15}{'cmpds':>7}{'flat':>7}{'degen':>8}"
          f"{'conflicted':>12}{'max spread':>12}")
    corpus = {}
    for target in TARGETS:
        path = os.path.join(root, target, "train_blind.jsonl")
        if not os.path.exists(path):
            print(f"{target:15} (no train_blind.jsonl)")
            continue
        n, flat, pct, conflicted, spread = corpus_degeneracy(load(path))
        corpus[target] = (n, flat, pct, conflicted, spread)
        print(f"{target:15}{n:7}{flat:7}{pct:7.1f}%{conflicted:12}{spread:12}")

    print("\n\nQ2 -- is the REFERENCE in a degeneracy class "
          "(this is the one that predicts failure)\n")
    print(f"{'target':15}{'reference':14}{'label':>7}   stereo twins in training")
    for target in TARGETS:
        path = os.path.join(root, target, "train_blind.jsonl")
        eval_path = os.path.join(root, target, "eval_set.json")
        if not (os.path.exists(path) and os.path.exists(eval_path)):
            continue
        with open(eval_path) as fh:
            ref = json.load(fh)["reference"]
        twins = reference_twins(load(path), ref["smiles"])
        labels = sorted({a for v in twins.values() for a in v})
        if twins:
            note = f"{len(twins)} twin(s), labels {labels}"
        else:
            note = "none (clean)"
        print(f"{target:15}{ref['name'][:13]:14}{ref['score']:>7}   {note}")

    print("\nNote: train_blind.jsonl has the reference held out, so a twin list "
          "here\nis the reference's neighbourhood WITHOUT itself. Under UNBLIND=1 "
          "the\nreference is injected alongside these twins.")


if __name__ == "__main__":
    main()
