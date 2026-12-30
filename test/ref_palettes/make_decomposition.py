"""Writes decomposition.json: the colours that pydyn's main gives the shock decomposition figures of a .mod file (figures.py, _decomposition_fills and
_others_fill; an index k as gfx.py draws it: tab20).   python3 make_decomposition.py PYDYN_CHECKOUT"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, sys.argv[1])
warnings.simplefilter("ignore")
import matplotlib
from pydyn import figures, palettes as P

cls = next(v for v in vars(figures).values() if isinstance(v, type) and "_decomposition_fills" in vars(v))
tab20 = matplotlib.colormaps["tab20"]


class Stub:                                            # what the two methods read of a run
    model = None

    def __init__(self, palette, pins):
        self.palette, self.pins = palette, pins

    def opt_raw(self, name):
        return None

    def _palette_scheme(self, colormap=None):
        return P.Scheme(self.palette, self.pins)


def hx(fill):
    c, kw = fill
    c = tab20((c - 1) % 20)[:3] if isinstance(c, int) else c
    return "#%02x%02x%02x" % tuple(int(round(255 * v)) for v in c) + kw.get("hatch", "")


P.shock_group_hint = lambda *a: None
cases = []
for palette in (None, "Dark2"):
    for pins in ({}, {"e2": "red"}):
        for screen in (False, True):
            for n in (3, 7, 8, 12, 20, 21, 25, 45):         # components, the initial values included
                if screen and n < 20:
                    continue
                s = Stub(palette, pins)
                labels = [f"e{i}" for i in range(1, n)] + ["Initial values"]
                cases.append(dict(palette=palette, pins=pins, screen=screen, n=n, looks=[hx(f) for f in cls._decomposition_fills(s, labels, False, screen)],
                                  others=hx(cls._others_fill(s))))
(Path(__file__).parent / "decomposition.json").write_text(json.dumps(cases) + "\n")
