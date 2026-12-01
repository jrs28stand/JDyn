#!/usr/bin/env python3
"""List the largest top-level functions in src/ (by line count), plus Any-typed container counts per file."""
import re, os, sys
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
rows = []; anyc = {}
for dp, _, fs in os.walk(root):
    for f in fs:
        if not f.endswith(".jl"): continue
        p = os.path.join(dp, f); rel = os.path.relpath(p, root)
        L = open(p).read().split("\n")
        anyc[rel] = sum(len(re.findall(r'Dict\{[A-Za-z]+,\s*Any\}|Vector\{Any\}|::Any\b', l)) for l in L)
        i = 0
        while i < len(L):
            m = re.match(r'(?:@inline\s+)?function\s+([^\s(]+)', L[i])
            if m:
                j = i + 1
                while j < len(L) and not re.match(r'end\b', L[j]): j += 1
                rows.append((j - i + 1, rel, i + 1, m.group(1)))
                i = j
            i += 1
rows.sort(reverse=True)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
for r in rows[:n]: print("%5d  %-34s L%-5d %s" % r)
print("\nfunctions >200 lines:", sum(1 for r in rows if r[0] > 200), " >100:", sum(1 for r in rows if r[0] > 100), " total:", len(rows))
print("\nAny-typed container/annotation counts (top 12):")
for k, v in sorted(anyc.items(), key=lambda kv: -kv[1])[:12]: print("%5d  %s" % (v, k))
print("total", sum(anyc.values()))
