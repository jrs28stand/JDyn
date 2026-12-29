"""References for test_obc_ahead.jl: the look-ahead of pydyn's particle filter (pydyn main cecf5410) and the filter itself, given its random numbers.

    PYTHONPATH=PYDYN_FOLDER python make_ahead_refs.py PYDYN_FOLDER [OUTPUT FOLDER]      (DYNARE_PREPROCESSOR set)
"""
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

ROOT = Path(sys.argv[1])
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
warnings.filterwarnings("ignore")
import pydyn                                                                                            # noqa: E402
from pydyn import enkf as en, obc_pf                                                                    # noqa: E402
from pydyn.enkf_estimation import occbin_problem                                                        # noqa: E402
from pydyn.obc_ahead import Ahead                                                                       # noqa: E402
from pydyn.obc_irf import build_engine                                                                  # noqa: E402
from pydyn.occbin import Occbin                                                                         # noqa: E402
from pydyn.occbin_estimation import OccbinEstimation                                                    # noqa: E402
from test_obc_ahead import PATTERNS, _cut                                                               # noqa: E402
from test_obc_pf import _many_problem, _simulate                                                        # noqa: E402

OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
out = {}
NB = 6                                                              # periods of the second-order start (200 in use): few draws to store
LATE = dict(PATTERNS, runs=[(2, slice(0, 5)), (3, slice(4, 7)), (0, 6), (slice(None), slice(0, 2))], full=[], ends=[(1, slice(5, None))],
            both=[(slice(None), slice(3, 5))])


class Given:
    """In place of ``enkf.Draws``."""
    def __init__(self, N, ns, nx, nb, seed):
        g = np.random.default_rng([seed, 1])
        self.N, self.i, self.b, self._cache = N, g.standard_normal((ns, N)), g.standard_normal((nx, N, nb)), {}

    def initial(self, dim):
        return self.i

    def burnin(self, t, nx):
        return self.b[:, :, t]


def run(tr, Y, R, Q, rows, N, seed, stored=None, **kw):
    """The filter with the draws written out."""
    T, k = Y.shape[1], np.linalg.matrix_rank(Q)
    d = Given(N, len(tr.h.ist), Q.shape[0], max(tr.nburn, 1) + tr.nburn_obc if tr.order == 2 else 1 + tr.nburn_obc, seed)
    g = np.random.default_rng([seed, 2])
    pf = [(g.random(), g.standard_normal((k, N)), g.chisquare(8.0, N) / 8.0, g.random()) for _ in range(T)]
    keep, period = en.Draws, obc_pf._period_draws
    obc_pf.Draws, obc_pf._period_draws = (lambda s: d), (lambda s, t, *a: pf[t])
    try:
        r = {n: obc_pf.regime_particle_filter(tr, Y, R, Q, N, 0, obs_rows=rows, check=False, **dict(kw, **o)) for n, o in
             dict(on={}, off=dict(look_ahead=False), pre=dict(presample=3), fast=dict(periods=False)).items()}
    finally:
        obc_pf.Draws, obc_pf._period_draws = keep, period
    for q in r.values():
        q.hide()
    n = tr.n
    res = {m: dict(loglik=q.log_likelihood, lik=q.lik, ess=q.ess, share=q.binding_share, shock=q.shock_size, unguided=q.unguided, total=q.filtered[:, -n:],
                   lumped=np.array(q.lumped, float).reshape(-1, 2)) for m, q in r.items()}
    return dict(res, draws=dict(initial=d.i, burnin=d.b, u0=[p[0] for p in pf], eta=np.stack([p[1] for p in pf], 2), chi=np.stack([p[2] for p in pf], 1),
                                u1=[p[3] for p in pf]))


def pieces(tr, Y, R, rows):
    a = Ahead(tr, Y, R, rows)
    at = {f"t{t + 1}": dict(C=v["C"], V=v["V"], y=v["y"], blind=v["blind"], flat=v["flat"], const=v["const"]) for t, v in a.at.items()}
    return dict(gap=a.gap, windows=np.array(a.windows, float).reshape(-1, 2), at=at, n=len(a.at))


def case(tag, tr, Y, R, Q, rows, N=0, **kw):
    out[tag] = dict(Y=Y, R=R, order=tr.order, scale=tr.initial_scale, nburn=tr.nburn, obc_burnin=tr.nburn_obc, N=N, psi=pieces(tr, Y, R, rows),
                    **(dict(run=run(tr, Y, R, Q, rows, N, len(out), **kw)) if N else {}))
    print(tag, out[tag]["psi"]["windows"].tolist(), out[tag].get("run", {}).get("on", {}).get("loglik"))


def corr(R, c):
    return R + c * np.sqrt(np.outer(np.diag(R), np.diag(R))) * (1 - np.eye(len(R)))


# the linear model of pydyn's tests: 5 states, 4 series
for order, kw, short in ((1, {}, ""), (2, dict(burnin=NB), ""), (1, dict(initial_scale=0.4), "_scale"), (1, dict(constrained_burnin=2), "_burnin")):
    _, tr, rows, Q, Y, R = _many_problem(tmp, 2, 9, order, **kw)
    for name, parts in LATE.items():
        if short and name not in ("late", "often"):
            continue
        case(f"many_o{order}{short}_{name}".replace(" ", "_"), tr, _cut(Y, *parts), corr(R, 0.3), Q, rows, 24)
if not (OUT / "many_k2.mod").exists():
    (OUT / "many_k2.mod").write_text((tmp / "many.mod").read_text())

# nk_occ.mod: samples that start at the bound
import shutil                                                                                           # noqa: E402
shutil.copy(ROOT / "reference" / "dynareobc_octave" / "nk_occ.mod", tmp)
m = pydyn.Model(pydyn.run_preprocessor(tmp / "nk_occ.mod"))
p = np.array(Occbin(m).params, float)
p[list(m.param_names).index("sig")] = 0.006
for order, form in ((1, "lcp"), (2, "lcp"), (2, "regime")):
    tr = en.EngineTransition(build_engine(Occbin(m, p), dict(obc_method="news", obc_order=order, obc_formulation=form)), burnin=NB if order == 2 else 200)
    rows = tr.obs_rows_of([m._ie[v] for v in ("c", "pi")])
    Y, R, B = _simulate(tr, rows, 7, 400, 0.01)
    b = B.astype(int)
    at = [t for t in range(5, 380) if b[t - 1:t + 3].all()]
    Y = Y[:, at[len(at) // 2]:][:, :10]
    for name, parts in dict(first=[(0, slice(0, 4))], second=[(1, slice(0, 4))], gap=[(1, slice(3, 6))], empty=[(slice(None), 0), (1, slice(0, 5))],
                            into=[(1, slice(2, 7)), (slice(None), slice(4, 6))]).items():
        case(f"nk_o{order}_{form}_{name}", tr, _cut(Y, *parts), R, np.eye(1), rows, 40)

# NKM: inflation missing in 12 periods, then in a gap
shutil.copy(ROOT / "reference" / "occest_nkm.mod", tmp)
m = pydyn.Model(pydyn.run_preprocessor(tmp / "occest_nkm.mod"))
f = loadmat(ROOT / "reference" / "occest_nkm_lik.mat", squeeze_me=True)
data, X = np.atleast_2d(f["data"].T).T, np.atleast_2d(f["X"])
D = data[:24].copy()
D[:6, 0] = np.nan
D[12:17, 1] = np.nan
D[14:16] = np.nan
for order, form in ((1, "lcp"), (1, "regime"), (2, "lcp"), (2, "regime")):
    e = OccbinEstimation(m, data={v: D[:, j] for j, v in enumerate(m.varobs)}, nobs=24, first_obs=1, obc_filter="particle", obc_method="news",
                         obc_order=order, obc_formulation=form)
    e._H0 = np.diag(0.05 * np.nanvar(data, axis=0))
    tr, Y, H, Q, _ = occbin_problem(e, X[:, 0] if X.shape[0] == e.n else X[0])
    tr.nburn = NB if order == 2 else tr.nburn
    case(f"nkm_o{order}_{form}", tr, Y, H, Q, tr.obs_rows_of(e._obs_decl), 40)
savemat(OUT / "pf_ahead.mat", out, do_compression=True)
