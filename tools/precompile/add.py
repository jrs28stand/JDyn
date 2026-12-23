"""The quick way to bring the lists up to date after source changes (README.md): traces made on images that hold the present lists show only what is missing.
    python3 tools/precompile/add.py OUTDIR TRACE_DIR ...      then  julia --project=. tools/precompile/encode.jl --add OUTDIR .
A statement is added when the compile time it saves, averaged over the traced files, is worth what it adds to every `using JDyn` (measured: about
0.5 ms for a method of JDyn with what it calls, 0.12 ms for one of Base)."""
import re, sys
from pathlib import Path
sys.argv, args = [sys.argv[0], "/dev/null"], sys.argv[1:]
src = (Path(__file__).resolve().parent / "select.py").read_text().split("SHARE =")[0]
exec(compile(src, "select.py", "exec"))                      # LINE, RUNTIME, read
cost, count, files = {}, {}, 0
for d in args[1:]:
    for name, rows in read(d):
        files += 1
        for s, c in rows.items():
            cost[s] = max(cost.get(s, 0), c); count[s] = count.get(s, 0) + 1
modules = lambda s: set(re.findall(r'(?<![\w.])([A-Z]\w*)\.', re.sub(r'"[^"]*"', '', s)))
base = lambda s: modules(s) <= {"Base", "Core", "LinearAlgebra", "Random", "Libdl", "Sockets", "SHA"}
worth = lambda s: 1000 * cost[s] * count[s] / files
new = {"start.raw": [], "jdyn.raw": []}
for s in sorted(cost, key=lambda s: -worth(s)):
    if worth(s) >= (0.12 if base(s) else 0.5): new["start.raw" if base(s) else "jdyn.raw"].append(s)
out = Path(args[0]); out.mkdir(parents=True, exist_ok=True)
for f, A in new.items():
    (out / f).write_text("\n".join(A) + "\n"); print(f"{f}: {len(A)} statements, {sum(cost[s] for s in A):.0f} s of compilation, {sum(worth(s) for s in A):.0f} ms a file")
left = [s for s in cost if s not in set(new["start.raw"]) | set(new["jdyn.raw"])]
print(f"left out: {len(left)} statements, {sum(worth(s) for s in left):.0f} ms a file; {files} files")
