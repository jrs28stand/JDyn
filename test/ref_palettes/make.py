"""Writes colours.txt and assign.json: what pydyn/palettes.py gives.   python3 make.py PYDYN_CHECKOUT"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, sys.argv[1])
warnings.simplefilter("ignore")
import matplotlib
import numpy as np
from pydyn import palettes as P

here = Path(__file__).parent


def hx(c):
    return "#%02x%02x%02x" % tuple(int(round(255 * v)) for v in c)


out = [f"# pydyn's colour lists (matplotlib {matplotlib.__version__}) at 5 and at 12 categories (empty: the same), 8 bits per channel: made by make.py"]
for name in P.names():
    a, b = (" ".join(hx(c)[1:] for c in P.colours(name, n)) for n in (5, 12))
    out.append(f"{name}|{a}|{'' if a == b else b}")
(here / "colours.txt").write_text("\n".join(out) + "\n")

cases = []
for pal in (None, "okabe_ito", "Set1", "tab20", "viridis", [[1, 0, 0], [0, 1, 0]]):
    for pins in ({}, {"e2": "#2a78d6"}, {"e1": "red", "e5": [10, 20, 30]}):
        for neutral in (False, True):
            for n in (6, 14, 25):
                q = np.array(pal, float) if isinstance(pal, list) else pal
                got = P.Scheme(q, pins).assign([f"e{i}" for i in range(1, n + 1)], neutral=neutral,
                                               base=lambda k: P.series_colours(k, [P.to_rgb(c) for c in P.PYDYN]))
                cases.append(dict(palette=pal, pins=pins, neutral=neutral, n=n, looks=[hx(c) + h for c, h in got.values()]))
(here / "assign.json").write_text(json.dumps(dict(calm=[hx(c) for c in P.calm_colours(40, P.PYDYN)], cases=cases)) + "\n")
