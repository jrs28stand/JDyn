"""Summarise cold_probe.py's output: python3 bench/tier2/cold_report.py OUTDIR/<engine> [-v]
Classes: `model` = a compiled specialisation that names a generated model module (var"##JDyn..."): it exists only after the user's
file was preprocessed; `jdyn` = a method of JDyn on ordinary types; `other` = Base and packages on ordinary types.
The times are Julia's (inference + native code of the specialisation and of what it inlines or first calls)."""
import collections, json, re, sys
from pathlib import Path
root = Path(sys.argv[1]); verbose = "-v" in sys.argv
LINE = re.compile(r'#=\s*([\d.]+) ms =#\s*(precompile\(.*)')
def cls(s):
    if 'var"##' in s and re.search(r'var"##(JDyn|_Obj|_Oct)', s) or "_WorkloadModel" in s: return "model"
    return "jdyn" if "JDyn" in s else "other"
def parse(p):
    out = []
    for l in open(p, errors="replace"):
        m = LINE.match(l)
        if m: out.append((float(m[1]) / 1000, m[2]))
    return out
seen = collections.defaultdict(lambda: [0.0, 0])
print(f"{'file':58s} {'cold':>7s} {'compile':>8s} {'second':>7s} | {'model':>6s} {'jdyn':>6s} {'other':>6s} {'untraced':>8s}   (s)")
for j in sorted(root.rglob("*.json")):
    d = json.loads(j.read_text()); t = parse(j.with_suffix(".trace")); c = collections.Counter()
    start = next((i for i, x in enumerate(t) if "probe" in x[1]), 0)
    t = t[start:]
    for ms, s in t:
        c[cls(s)] += ms; seen[s][0] += ms; seen[s][1] += 1
    tot = sum(c.values())
    print(f"{str(j.relative_to(root).with_suffix('')):58s} {d['cold']:7.2f} {d['compile']:8.2f} {d['second']:7.2f} | {c['model']:6.2f} {c['jdyn']:6.2f} {c['other']:6.2f} {d['compile'] - tot:8.2f}"
          + ("" if d["status"] == "ok" else "   " + d["status"][:80]))
    if verbose:
        for ms, s in sorted(t, reverse=True)[:12]: print(f"      {ms:6.2f} {cls(s):5s} {s[17:190]}")
