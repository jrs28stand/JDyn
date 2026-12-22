#!/usr/bin/env python3
"""Methods audit helper: renumber (with --renumber) the numbered rows of docs/METHODS_AUDIT.md in order of appearance and count the
'Current' column (first state of each row) of the audit tables. Usage: python3 tools/methods_audit/count_rows.py [--renumber] [file]"""
import re, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0] if args else "docs/METHODS_AUDIT.md"
text = open(path).read()
head, sep, body = text.partition("\n## 1. ")
rows = list(re.finditer(r"^\| (\d+) \|", body, flags=re.M))
mapping = {}
if "--renumber" in sys.argv:
    out, last = [], 0
    for k, m in enumerate(rows, 1):
        mapping[int(m.group(1))] = k
        out.append(body[last:m.start()]); out.append(f"| {k} |"); last = m.end()
    out.append(body[last:])
    body = "".join(out)
    open(path, "w").write(head + sep + body)
    print("MAP", " ".join(f"{o}->{n}" for o, n in mapping.items() if o != n))
codes = ["EQUIV-W", "EQUIV-U", "EXACT", "FIXED", "SUBST", "IGNORED", "REFUSED", "UNREACHED", "R3", "NOT-EXAMINED", "extension"]
counts, which = {}, {}
for line in body.splitlines():
    m = re.match(r"^\| (\d+) \|", line)
    if not m:
        continue
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    cur = cells[3]
    code = next((c for c in codes if cur.startswith(c)), "?" + cur)
    counts[code] = counts.get(code, 0) + 1
    which.setdefault(code, []).append(int(m.group(1)))
for c in codes + [k for k in counts if k not in codes]:
    if c in counts:
        print(f"{c}\t{counts[c]}\t{', '.join(map(str, which[c]))}")
print("TOTAL", sum(counts.values()))
