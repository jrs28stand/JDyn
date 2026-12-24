"""Step 2 of tools/precompile (README.md): traces -> three raw statement lists, each with a core part and the rest: JDynStart's (methods of Base on Base's
own types: only the image of a package without dependencies keeps their code), JDynWarm's and JDyn's.
    python3 tools/precompile/select.py OUTDIR FIRST_TRACE_DIR TRACE_DIR ...
FIRST_TRACE_DIR: the traces of the files of corpus_first.txt, made while the image held none of this list. Later traces only show what was
still missing from the image they ran on. Core = every statement of the first traces, and those of the later traces that three or more files
need; the rest is compiled only at JDYN_PRECOMPILE_WORKLOAD=full. The core is split by compile time: statements that eight or more
files need first, then feature area by feature area, so that what belongs together is compiled together."""
import re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
LINE = re.compile(r'#=\s*([\d.]+) ms =#\s*(precompile\(.*)')
RUNTIME = re.compile(r'var"##(JDynM|JDynO|JDynS|_Obj|_Oct)|_BlockCode\.|_Workload|Main\.|JDyn\._|XLSX|XML\.|FixedPoint|\bMAT\.|HDF5|Distributions\.|StatsBase|PDMats|FillArrays|MatrixEquations|LinearMaps')       # made from the user's model, or not loaded yet
held = (HERE / "held_out.txt").read_text().split()
def read(d):
    for p in sorted(Path(d).rglob("*.trace")):
        if any(str(p).endswith("/" + h + ".trace") for h in held): continue
        rows = {}
        for l in open(p, errors="replace"):
            m = LINE.match(l)
            if m:
                s = m[2].strip().split(" # recompile")[0]
                if s.endswith("})") and not RUNTIME.search(s): rows[s] = max(rows.get(s, 0), float(m[1]) / 1000)
        yield str(p.relative_to(d)).split("/", 1)[-1], rows
SHARE = 0.38          # JDynWarm's part: it also compiles what both halves call, so equal parts would give it the larger build
cost, count, area, first = {}, {}, {}, set()
for k, d in enumerate(sys.argv[2:]):
    for name, rows in read(d):
        for s, c in rows.items():
            cost[s] = max(cost.get(s, 0), c); count[s] = count.get(s, 0) + 1; area[s] = min(area.get(s, "~"), name)
            if k == 0: first.add(s)
core = [s for s in cost if s in first or count[s] >= 3]
order = lambda A: sorted((s for s in A if count[s] >= 8), key=lambda s: -cost[s]) + sorted((s for s in A if count[s] < 8), key=lambda s: (area[s], -cost[s]))
total = lambda A: sum(cost[s] for s in A)
rest = [s for s in cost if s not in set(core)]
# the modules that are part of Julia's system image
modules = lambda s: set(re.findall(r'(?<![\w.])([A-Z]\w*)\.', re.sub(r'"[^"]*"', '', s)))
base = {s for s in cost if modules(s) <= {"Base", "Core", "LinearAlgebra", "Random", "Libdl", "Sockets", "SHA"}}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
halves = {}
for name, A in (("core", order(core)), ("rest", order(rest))):
    start = [s for s in A if s in base]; A = [s for s in A if s not in base]
    T, c = total(A), 0.0; a, b = [], []
    for s in A:
        (a if c < SHARE * T else b).append(s); c += cost[s]
    halves[name] = (a, b, start); print(f"{name}: {len(A)} statements, {T:.0f} s of compilation")
for i, f in enumerate(("warm.raw", "jdyn.raw", "start.raw")):
    (out / f).write_text("\n".join(halves["core"][i]) + "\n#full\n" + "\n".join(halves["rest"][i]) + "\n")
