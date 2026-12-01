#!/usr/bin/env python3
"""Static file->file dependency graph of src/ (identifier-level, approximate).
Edge A->B (A uses B) when A mentions an identifier whose only definer(s) are in B (not A).
Usage: depgraph.py [--json out.json]"""
import re, sys, os, json, collections
root = os.path.join(os.path.dirname(__file__), "..", "..", "src")
root = os.path.abspath(root)
inc = re.findall(r'include\("([^"]+)"\)', open(os.path.join(root, "JDyn.jl")).read())
files = [f for f in inc if f != "precompile.jl"]
order = {f: i for i, f in enumerate(files)}
defre = [re.compile(p, re.M) for p in (
    r'^(?:@inline\s+|@noinline\s+|Base\.@propagate_inbounds\s+)?function\s+([A-Za-z_][A-Za-z0-9_!]*)',
    r'^(?:@inline\s+)?([A-Za-z_][A-Za-z0-9_!]*)(?:\{[^}]*\})?\([^=\n]*\)\s*(?:where\s+[^=]+)?=[^=]',
    r'^(?:mutable\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)',
    r'^abstract\s+type\s+([A-Za-z_][A-Za-z0-9_]*)',
    r'^const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=',
    r'^macro\s+([A-Za-z_][A-Za-z0-9_]*)',
    r'^([A-Z_][A-Z0-9_]{2,})\s*=[^=]',
)]
def strip(s):
    s = re.sub(r'"""(?:.|\n)*?"""', '""', s)
    s = re.sub(r'#=(?:.|\n)*?=#', '', s)
    s = re.sub(r'#[^\n]*', '', s)
    s = re.sub(r'"(?:\\.|[^"\\\n])*"', '""', s)
    return s
txt = {f: strip(open(os.path.join(root, f)).read()) for f in files}
defs = collections.defaultdict(set)
for f, s in txt.items():
    for r in defre:
        for m in r.finditer(s):
            n = m.group(1)
            if len(n) > 3: defs[n].add(f)
# qualified Base extensions (function Base.foo / Base.foo(...)=) are not "definitions" of a JDyn name
idre = re.compile(r'[A-Za-z_][A-Za-z0-9_!]*')
uses = {f: set(idre.findall(s)) for f, s in txt.items()}
edges = collections.defaultdict(lambda: collections.defaultdict(set))
for f in files:
    for n in uses[f]:
        if n in defs and f not in defs[n] and len(defs[n]) <= 2:
            for g in defs[n]:
                edges[f][g].add(n)
out = {f: {g: sorted(ns) for g, ns in edges[f].items()} for f in files}
if "--json" in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index("--json")+1], "w"), indent=1)
else:
    for f in files:
        print(f"{f} ({len(txt[f].splitlines())}L) ->", ", ".join(f"{g}:{len(ns)}" for g, ns in sorted(edges[f].items(), key=lambda kv: -len(kv[1]))))
