"""CPU precheck: probe selection and prompt substitution, no GPU, no model.
Run before spending GPU hours on zeroshot_probe.py."""
import pool_common as pc
src = open("zeroshot_probe.py").read().split("def main()")[0]
ns = {}
exec(compile(src, "zp", "exec"), ns)
ok = True
for t in ns["TARGETS"]:
    ref = pc.reference_of(t)
    act = pc.load_actives(t)
    pr = ns["pick_probes"](act, ref["smiles"], ns["PROBE_N"], ns["SEED"])
    leak = ref["smiles"] in dict(pr)
    labs = [v for _, v in pr]
    try:
        p = ns["prompt_for"](ref["prompt"], pr[0][0])
        psub = ("Drug SMILES: " + pr[0][0]) in p
    except Exception as e:
        psub = f"ERR {e}"
    print(f"{t:14s} actives={len(act):5d} probes={len(pr):3d} leak={leak} "
          f"labels=({min(labs):.0f},{max(labs):.0f}) ref_label={ref['real']} "
          f"prompt_ok={psub}", flush=True)
    if leak or len(pr) < 10 or psub is not True:
        ok = False
print("\nPRECHECK", "PASS" if ok else "FAIL")
