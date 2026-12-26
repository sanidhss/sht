"""try01 -- build and freeze the router's evaluation set.

Nothing is scored here. This only builds the ruler, exactly as
06_equalized_pool/try01 did for the drug pool.

The router (ROUTER_PIPELINE.md) must be fitted and cross-validated on many more
diseases than the 13 the thesis has used so far. n=13 cannot support a 12-feature
model: fitting on 13 points and reporting accuracy on those same points is the
01/try12 triage rule's flaw at larger scale.

EXCLUSION CRITERIA ARE PRE-REGISTERED HERE, BEFORE ANY LABEL EXISTS.
A target excluded after seeing its result is the oldest error in this project.

E1  disease carries >=1 `indication` edge to a drug in frozen pool_v1
E2  disease carries >=1 `disease_protein` gene
E3  gene count in [1, 50]        -- excludes umbrella nodes that are not one disease
E4  every answer drug has >=2 total PrimeKG edges
      try12: a drug whose ONLY edge is the held-out indication becomes an isolated
      node in the training graph, gets an all-zero RGCN embedding (no self-loop) and
      is scored EXACTLY 0.0 by DistMult. Such drugs are structurally unscoreable
      under a blind split, not misses. The zero-score set and the zero-train-degree
      set were identical in 6/6 runs.
E5  disease node degree >= 3 (non-drug edges)
      Below this there is no neighbourhood for a prototype to be computed from;
      TTR hereditary (4 edges) gave no signal and best_cos 0.000.

E6  every answer drug is the answer for <= MAX_PROMISCUITY diseases in the set
      Added after the second run (sha256 6fc600c..., 615 diseases in 54 families),
      when the family leak-check revealed that **509 of 615 diseases collapse into a
      SINGLE family**, chained entirely by corticosteroids:

        DB01380 cortisone 83 diseases   DB00620 triamcinolone 80
        DB01234 dexamethasone 82        DB00741 hydrocortisone 79
        DB00860 prednisolone 81         DB00443 betamethasone 72

      PrimeKG's `indication` edges are dominated by broad symptomatic agents. A
      "correct answer" of prednisolone for 81 rare diseases is not a mechanism-specific
      repurposing target -- it is anti-inflammatory symptomatic care. Keeping these
      would (a) not test what this thesis is about, (b) destroy grouped CV, since they
      are not independent units, and (c) inflate apparent performance, because any
      method that learns "rank corticosteroids highly" scores well on 80 diseases at
      once. That is 03/try17's category-not-disease failure, rebuilt into the ruler.

      CHOOSING THE THRESHOLD, answer-free. The sensitivity sweep is computed before
      the primary threshold is applied, and the number of independent FAMILIES -- the
      unit of statistical power under grouped CV -- is not monotonic in the limit:

        limit    diseases   single-drug   families
          3         137          87          85
          5         212         119         103     <- family count peaks here
         10         364         158          98     <- primary
         20         418         162          84
         50         522         219          73
        none        615         223          54

      Loosening the limit buys diseases but chains families together, so past ~5 it
      costs power. 5 and 10 are within 5% of each other on family count; **10 is the
      primary because it retains ~70% more diseases to fit on at essentially equal CV
      granularity.** The limit-5 set is the pre-registered robustness check, and both
      are reported.

      This criterion uses only graph structure -- no label, no model, no result -- so
      it cannot be tuned toward an outcome. That it also retains every
      mechanism-specific drug already studied (imatinib 10 nodes, midostaurin 5,
      tafamidis 4, migalastat 3, dantrolene 2, miglustat 2, sapropterin 2,
      nitisinone 1, CF modulators 1 each) is a consequence, not the reason.

STRATA (recorded, not filtered):
  single-drug (exactly 1 pool indication)  -> primary analysis, clean single answer
  multi-drug  (>1)                         -> robustness check with a top-k metric

FAMILY GROUPING (recorded, used later for grouped cross-validation):
  Connected components over THREE link types, unioned:
    L1  a `disease_disease` edge
    L2  a SHARED ANSWER DRUG
    L3  gene-set Jaccard >= GENE_JACCARD between the two diseases

  L2 and L3 were added after the first run (sha256 5976a45..., 387 families) because
  the known-13 audit showed L1 alone does NOT capture this project's documented
  leakage structure. Every one of these landed in a DIFFERENT family under L1:

    Fabry (fam_0111) vs chylomicron retention disease (fam_0100)
        -- try18: the duplicate node carrying all 23 Fabry genes AND the migalastat
           indication. This is the pair that voided Fabry's top-0.2% result.
    Gaucher (fam_0047) vs Niemann-Pick (fam_0008)
        -- try14/try18: the 2-hop sibling path that drives miglustat's rank.
    malignant hyperthermia of anesthesia (fam_0177) vs exercise-induced MH (fam_0323)
    ATTRV122I amyloidosis (fam_0369) vs the amyloidosis cluster (fam_0022)

  If two diseases share an answer drug, a router trained on one has effectively seen
  the other's answer. Splitting by node, or by disease_disease alone, leaks across CV
  folds -- the same class of error as 01/try14's hard negatives and 03/try18's
  duplicate. L2 catches all four cases above; L3 additionally catches diseases that
  share a mechanism without sharing an approved drug.

  **The unit of statistical power is the family, not the disease.** Report both.

Outputs (to OUT_DIR):
  disease_set_v1.json      the frozen set, sorted, byte-stable
  disease_set_v1.sha256    its fingerprint; every later router script verifies it
  SET_REPORT.md            counts, the filter waterfall, the known-13 audit
  excluded.csv             every disease that failed, with the criterion that cut it
"""

import csv
import hashlib
import json
import os
import sys
from collections import defaultdict

POOL_DIR = "/work/hdd/bisa/sshah21/results/equalized_pool"
POOL_JSON = os.path.join(POOL_DIR, "pool_v1.json")
POOL_SHA = os.path.join(POOL_DIR, "pool_v1.sha256")
KG = "/work/hdd/bisa/sshah21/primekg/kg.csv"
OUT_DIR = "/work/hdd/bisa/sshah21/results/router/disease_set"

MIN_GENES, MAX_GENES = 1, 50
MIN_DRUG_EDGES = 2
MIN_DISEASE_DEGREE = 3
GENE_JACCARD = 0.5
MAX_PROMISCUITY = 10

# The 13 (disease, drug) cells the thesis has already evaluated, by DrugBank id.
# Used ONLY to audit how many survive the pre-registered filters -- never to tune
# them. Named by the drug because PrimeKG disease names are not stable handles.
KNOWN_DRUGS = {
    "DB05018": "migalastat (Fabry)",
    "DB00419": "miglustat (Gaucher)",
    "DB09280": "lumacaftor (CF)",
    "DB11644": "tafamidis (ATTR)",
    "DB01219": "dantrolene (malignant hyperthermia)",
    "DB00619": "imatinib (CEL)",
    "DB06595": "midostaurin (systemic mastocytosis)",
    "DB00348": "nitisinone (tyrosinemia)",
    "DB00360": "sapropterin (PKU)",
    "DB06212": "tolvaptan (NSIAD, not in pool)",
    "DB06742": "ambroxol (Gaucher chaperone, not in pool)",
    "DB08820": "ivacaftor (CF)",
    "DB11712": "tezacaftor (CF)",
}


def verify_pool():
    """Exits non-zero on mismatch. A silently different pool would make this set
    incomparable with every Part 1 number."""
    with open(POOL_SHA) as fh:
        expected = fh.read().split()[0].strip()
    h = hashlib.sha256()
    with open(POOL_JSON, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        print(f"FATAL: pool sha256 mismatch\n  expected {expected}\n  actual   {h.hexdigest()}")
        sys.exit(2)
    pool = json.load(open(POOL_JSON))
    print(f"pool verified: {len(pool)} records, sha256 {h.hexdigest()}", flush=True)
    return pool


def scan_kg(pool_ids):
    """One streaming pass over kg.csv (981 MB). Collects only what the criteria need.

    PrimeKG lists most relations in BOTH orientations, so every branch accepts either
    and de-duplicates into sets.
    """
    ind = defaultdict(set)        # disease_idx -> {drugbank_id in pool}
    genes = defaultdict(set)      # disease_idx -> {gene idx}
    phen = defaultdict(set)       # disease_idx -> {phenotype idx}
    dis_deg = defaultdict(int)    # disease_idx -> non-drug edge count
    dd = defaultdict(set)         # disease_idx -> {disease idx}   (family grouping)
    drug_deg = defaultdict(int)   # drugbank_id -> total edge count
    name = {}                     # disease_idx -> display name
    dis_id = {}                   # disease_idx -> PrimeKG disease id

    DRUG_REL = {"indication", "contraindication", "off-label use",
                "drug_drug", "drug_protein", "drug_effect"}

    with open(KG, newline="") as fh:
        for n, r in enumerate(csv.DictReader(fh)):
            if n and n % 2_000_000 == 0:
                print(f"  ...{n:,} rows", flush=True)
            rel, xt, yt = r["relation"], r["x_type"], r["y_type"]

            if rel in DRUG_REL:
                if xt == "drug":
                    drug_deg[r["x_id"]] += 1
                if yt == "drug":
                    drug_deg[r["y_id"]] += 1

            # orient disease-bearing edges
            if xt == "disease":
                di, dname, did, other_t, other_i = (
                    r["x_index"], r["x_name"], r["x_id"], yt, r["y_index"])
                other_drug = r["y_id"] if yt == "drug" else None
            elif yt == "disease":
                di, dname, did, other_t, other_i = (
                    r["y_index"], r["y_name"], r["y_id"], xt, r["x_index"])
                other_drug = r["x_id"] if xt == "drug" else None
            else:
                continue

            name.setdefault(di, dname)
            dis_id.setdefault(di, did)

            if rel == "indication" and other_drug is not None:
                if other_drug in pool_ids:
                    ind[di].add(other_drug)
            elif rel == "disease_protein":
                genes[di].add(other_i)
            elif rel == "disease_phenotype_positive":
                phen[di].add(other_i)
            elif rel == "disease_disease" and other_t == "disease":
                dd[di].add(other_i)

            if other_t != "drug":
                dis_deg[di] += 1

    return ind, genes, phen, dis_deg, dd, drug_deg, name, dis_id


def families(keep, dd, ind, genes, quiet=False):
    """Connected components over three link types (see module docstring): a
    disease_disease edge (L1), a shared answer drug (L2), or gene-set Jaccard >=
    GENE_JACCARD (L3). Union-find.

    L2 is the one that matters most: if two diseases share an answer drug, a router
    trained on one has effectively seen the other's answer.
    """
    parent = {d: d for d in keep}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # L1 -- disease_disease edges
    n1 = 0
    for d in keep:
        for nb in dd.get(d, ()):
            if nb in parent and find(d) != find(nb):
                union(d, nb)
                n1 += 1

    # L2 -- shared answer drug
    by_drug = defaultdict(list)
    for d in keep:
        for g in ind[d]:
            by_drug[g].append(d)
    n2 = 0
    for members in by_drug.values():
        for other in members[1:]:
            if find(members[0]) != find(other):
                union(members[0], other)
                n2 += 1

    # L3 -- gene-set Jaccard. Only compared within diseases sharing >=1 gene, so this
    # is a sparse pass rather than 615^2.
    by_gene = defaultdict(list)
    for d in keep:
        for g in genes[d]:
            by_gene[g].append(d)
    seen, n3 = set(), 0
    for members in by_gene.values():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                ga, gb = genes[a], genes[b]
                if len(ga | gb) and len(ga & gb) / len(ga | gb) >= GENE_JACCARD:
                    if find(a) != find(b):
                        union(a, b)
                        n3 += 1
    if not quiet:
        print(f"  family links: L1 disease_disease={n1}, L2 shared-drug={n2}, "
              f"L3 gene-jaccard>={GENE_JACCARD}={n3}", flush=True)

    comp = defaultdict(list)
    for d in keep:
        comp[find(d)].append(d)
    # stable family ids: order by smallest member index
    fam = {}
    for i, (_, members) in enumerate(
            sorted(comp.items(), key=lambda kv: min(int(m) for m in kv[1]))):
        for m in members:
            fam[m] = f"fam_{i:04d}"
    return fam


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pool = verify_pool()
    pool_ids = {r["drugbank_id"] for r in pool}
    pool_name = {r["drugbank_id"]: r["name"] for r in pool}

    print(f"scanning {KG} ...", flush=True)
    ind, genes, phen, dis_deg, dd, drug_deg, name, dis_id = scan_kg(pool_ids)
    print(f"diseases touched: {len(name):,}", flush=True)

    waterfall, excluded, keep = [], [], {}
    cand = set(ind)
    waterfall.append(("E1  >=1 pool-drug indication", len(cand)))

    step = {d for d in cand if genes.get(d)}
    for d in cand - step:
        excluded.append((d, name[d], "E2 no disease_protein gene"))
    waterfall.append(("E2  >=1 gene", len(step)))

    step2 = {d for d in step if MIN_GENES <= len(genes[d]) <= MAX_GENES}
    for d in step - step2:
        excluded.append((d, name[d], f"E3 gene count {len(genes[d])} outside [{MIN_GENES},{MAX_GENES}]"))
    waterfall.append((f"E3  genes in [{MIN_GENES},{MAX_GENES}]", len(step2)))

    step3 = set()
    for d in step2:
        bad = [g for g in ind[d] if drug_deg.get(g, 0) < MIN_DRUG_EDGES]
        if bad:
            excluded.append((d, name[d],
                             f"E4 answer drug(s) with <{MIN_DRUG_EDGES} edges: "
                             + ";".join(sorted(bad))))
        else:
            step3.add(d)
    waterfall.append((f"E4  every answer drug has >={MIN_DRUG_EDGES} edges", len(step3)))

    step4 = {d for d in step3 if dis_deg.get(d, 0) >= MIN_DISEASE_DEGREE}
    for d in step3 - step4:
        excluded.append((d, name[d], f"E5 disease degree {dis_deg.get(d,0)} < {MIN_DISEASE_DEGREE}"))
    waterfall.append((f"E5  disease degree >= {MIN_DISEASE_DEGREE}", len(step4)))

    # E6 -- drug promiscuity, counted within the E1-E5 survivors
    promisc = defaultdict(int)
    for d in step4:
        for g in ind[d]:
            promisc[g] += 1

    def apply_e6(cands, limit):
        return {d for d in cands if all(promisc[g] <= limit for g in ind[d])}

    # sensitivity table, computed before the primary threshold is applied
    sens = []
    for limit in (3, 5, 10, 20, 50, 10 ** 9):
        kept_l = apply_e6(step4, limit)
        fam_l = families(kept_l, dd, ind, genes, quiet=True)
        sens.append((limit, len(kept_l),
                     sum(1 for d in kept_l if len(ind[d]) == 1),
                     len(set(fam_l.values()))))

    step5 = apply_e6(step4, MAX_PROMISCUITY)
    for d in step4 - step5:
        worst = max(ind[d], key=lambda g: promisc[g])
        excluded.append((d, name[d],
                         f"E6 answer drug {worst} is the answer for {promisc[worst]} "
                         f"diseases (> {MAX_PROMISCUITY})"))
    waterfall.append((f"E6  every answer drug used by <= {MAX_PROMISCUITY} diseases",
                      len(step5)))

    step4 = step5
    fam = families(step4, dd, ind, genes)
    for d in sorted(step4, key=lambda x: int(x)):
        drugs = sorted(ind[d])
        keep[d] = {
            "disease_index": int(d),
            "disease_id": dis_id[d],
            "disease_name": name[d],
            "answer_drugs": drugs,
            "answer_drug_names": [pool_name[g] for g in drugs],
            "stratum": "single_drug" if len(drugs) == 1 else "multi_drug",
            "n_genes": len(genes[d]),
            "genes": sorted(genes[d], key=int),
            "n_phenotypes": len(phen.get(d, ())),
            "disease_degree": dis_deg.get(d, 0),
            "n_disease_neighbours": len(dd.get(d, ())),
            "family": fam[d],
        }

    payload = {
        "version": 1,
        "built": "17-12-2026",
        "pool_sha256": open(POOL_SHA).read().split()[0].strip(),
        "criteria": {
            "E1": ">=1 indication edge to a drug in pool_v1",
            "E2": ">=1 disease_protein gene",
            "E3": f"gene count in [{MIN_GENES},{MAX_GENES}]",
            "E4": f"every answer drug has >={MIN_DRUG_EDGES} total PrimeKG edges (try12 isolated-node rule)",
            "E5": f"disease node degree (non-drug) >= {MIN_DISEASE_DEGREE}",
            "E6": f"every answer drug is the answer for <= {MAX_PROMISCUITY} diseases in the set",
        },
        "n_total": len(keep),
        "n_single_drug": sum(1 for v in keep.values() if v["stratum"] == "single_drug"),
        "n_multi_drug": sum(1 for v in keep.values() if v["stratum"] == "multi_drug"),
        "n_families": len({v["family"] for v in keep.values()}),
        "diseases": keep,
    }

    out = os.path.join(OUT_DIR, "disease_set_v1.json")
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    with open(os.path.join(OUT_DIR, "disease_set_v1.sha256"), "w") as fh:
        fh.write(f"{h}  disease_set_v1.json\n")

    with open(os.path.join(OUT_DIR, "excluded.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["disease_index", "disease_name", "criterion"])
        for row in sorted(excluded, key=lambda r: int(r[0])):
            w.writerow(row)

    # known-13 audit: which already-studied cells survive, and why the rest do not
    audit = []
    for db, label in sorted(KNOWN_DRUGS.items()):
        if db not in pool_ids:
            audit.append((label, db, "-", "NOT IN POOL_V1"))
            continue
        hits = [d for d in keep if db in keep[d]["answer_drugs"]]
        if hits:
            for d in hits:
                audit.append((label, db, keep[d]["disease_name"],
                              f"KEPT ({keep[d]['stratum']}, {keep[d]['family']})"))
        else:
            where = [d for d in ind if db in ind[d]]
            audit.append((label, db, "; ".join(sorted(name[d] for d in where))[:60] or "-",
                          "excluded or no indication edge"))

    fam_sizes = defaultdict(int)
    for v in keep.values():
        fam_sizes[v["family"]] += 1
    big = sorted(fam_sizes.items(), key=lambda kv: -kv[1])[:10]

    # Leak check: no answer drug may appear in two different families. If one does,
    # grouped CV would train on one disease's answer and test on another's.
    drug_fams = defaultdict(set)
    for v in keep.values():
        for g in v["answer_drugs"]:
            drug_fams[g].add(v["family"])
    straddlers = {g: sorted(f) for g, f in drug_fams.items() if len(f) > 1}
    print(f"leak check: {len(straddlers)} answer drugs span >1 family "
          f"(must be 0)", flush=True)

    with open(os.path.join(OUT_DIR, "SET_REPORT.md"), "w") as fh:
        fh.write("# disease_set_v1 -- the router's frozen evaluation set\n\n")
        fh.write(f"Built 17-12-2026. sha256 `{h}`\n\n")
        fh.write(f"Pool: `pool_v1.json`, sha256 `{payload['pool_sha256'][:16]}...`\n\n")
        fh.write("## Filter waterfall\n\n| criterion | diseases remaining |\n|---|---|\n")
        for label, n in waterfall:
            fh.write(f"| {label} | {n} |\n")
        fh.write(f"\n**Kept: {payload['n_total']}** "
                 f"({payload['n_single_drug']} single-drug, "
                 f"{payload['n_multi_drug']} multi-drug) "
                 f"in {payload['n_families']} families.\n\n")
        fh.write("## E6 sensitivity -- effect of the promiscuity limit\n\n")
        fh.write("Computed before the primary threshold was applied.\n\n")
        fh.write("| max diseases per answer drug | diseases | single-drug | families |\n|---|---|---|---|\n")
        for limit, nk, nsd, nf in sens:
            lab = "no limit" if limit > 10**8 else str(limit)
            star = "  <-- **primary**" if limit == MAX_PROMISCUITY else ""
            fh.write(f"| {lab} | {nk} | {nsd} | {nf}{star} |\n")
        fh.write("\n")
        fh.write("## Largest families (grouped-CV units)\n\n| family | n |\n|---|---|\n")
        for f, n in big:
            fh.write(f"| {f} | {n} |\n")
        fh.write(f"\n**Statistical power is {payload['n_families']} families, "
                 f"not {payload['n_total']} diseases.** Grouped CV must split on "
                 "`family`.\n\n")
        fh.write("### Leak check\n\n")
        if straddlers:
            fh.write(f"**FAILED: {len(straddlers)} answer drug(s) span more than one "
                     "family.** Grouped CV would train on one disease's answer and test "
                     "on another's.\n\n| drug | families |\n|---|---|\n")
            for g, fs in sorted(straddlers.items()):
                fh.write(f"| {g} | {', '.join(fs)} |\n")
        else:
            fh.write("PASSED: every answer drug is confined to one family, so no fold "
                     "can train on another fold's answer.\n")
        fh.write("\n## Audit: the 13 already-studied cells\n\n")
        fh.write("Reported only to show how the pre-registered filters treat known cases. "
                 "**No criterion was chosen or changed after seeing this table.**\n\n")
        fh.write("| drug | drugbank | disease node | outcome |\n|---|---|---|---|\n")
        for a in audit:
            fh.write("| " + " | ".join(a) + " |\n")

    print(f"\nkept {payload['n_total']} diseases "
          f"({payload['n_single_drug']} single-drug) in {payload['n_families']} families")
    print(f"sha256 {h}")
    print(f"wrote {OUT_DIR}/{{disease_set_v1.json,disease_set_v1.sha256,SET_REPORT.md,excluded.csv}}")


if __name__ == "__main__":
    main()
