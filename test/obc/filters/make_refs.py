"""Reference values of pydyn's particle and ensemble Kalman filters for test/test_obc_pf.jl and test/test_obc_enkf.jl.

pydyn's random numbers are written out with its results, so that JDyn runs the same filter on the same draws.

    PYTHONPATH=<pydyn> OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 make_refs.py <pydyn checkout> [output directory]
"""
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

import pydyn
from pydyn import enkf as en
from pydyn.obc_irf import build_engine
from pydyn.obc_pf import regime_particle_filter
from pydyn.occbin import Occbin
from pydyn.occbin_estimation import OccbinEstimation

warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
REF = ROOT / "reference"
sys.path.insert(0, str(ROOT / "tests"))
from test_obc_pf import _exact, _simulate                                                              # noqa: E402


def load(path):
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(path, tmp / Path(path).name)
    return pydyn.Model(pydyn.run_preprocessor(tmp / Path(path).name))


def pf_draws(seed, N, k, T, dof, nx, ns, nburn):
    """The draws of regime_particle_filter: initial, burn-in of the second-order component, per period (u0, eta, chi)."""
    s = dict(en.DEFAULTS, members=N, draws="random", moment_matching=False, seed=seed)
    d = en.Draws(s)
    out = dict(initial=d.initial(ns))
    out["burnin"] = np.stack([d.burnin(t, nx) for t in range(nburn)], axis=2) if nburn else np.zeros((nx, N, 0))
    u0, eta, chi = np.empty(T), np.empty((k, N, T)), np.empty((N, T))
    for t in range(T):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 7, t]))
        u0[t], eta[:, :, t], chi[:, t] = rng.random(), rng.standard_normal((k, N)), rng.chisquare(dof, N) / dof
    out.update(u0=u0, eta=eta, chi=chi)
    return out


def enkf_draws(e, T, nx, p, ns, k, nburn):
    """The draws of the ensemble filter of ``e`` (pydyn draws shocks and measurement noise jointly)."""
    d = en.Draws(dict(e.enkf_options))
    N = d.N
    out = dict(initial=d.initial(ns))
    out["burnin"] = np.stack([d.burnin(t, nx) for t in range(nburn)], axis=2) if nburn else np.zeros((nx, N, 0))
    z = [d.period(t, nx, p) for t in range(T)]
    out["shocks"] = np.stack([a for a, _ in z], axis=2)
    out["measurement"] = np.stack([b for _, b in z], axis=2)
    prop = [d.proposal(t, k) for t in range(T)]
    out["prop_eta"] = np.stack([a for a, _, _ in prop], axis=2)
    out["prop_chi"] = np.stack([b for _, b, _ in prop], axis=1)
    out["prop_un"] = np.stack([c for _, _, c in prop], axis=1)
    return out


# ------------------------------------------------------------------------------------------------ nk_occ.mod
nk = load(REF / "dynareobc_octave" / "nk_occ.mod")
p0, names = np.array(Occbin(nk).params, float), list(nk.param_names)


def transition(order, form="auto", sig=0.006):
    p = p0.copy()
    p[names.index("sig")] = sig
    tr = en.EngineTransition(build_engine(Occbin(nk, p), dict(obc_method="news", obc_order=order, obc_formulation=form)))
    return tr


OBS = ["c", "pi"]
nkout = {}
for order, form in ((1, "auto"), (2, "auto"), (2, "regime")):
    tr = transition(order, form)
    rows = tr.obs_rows_of([nk._ie[v] for v in OBS])
    Y, R, B = _simulate(tr, rows, 4, 80, 0.01)
    Z = Y.copy()
    Z[np.random.default_rng(1).random(Y.shape) < 0.3] = np.nan
    Z[:, 20:24] = np.nan
    tag = f"o{order}" + ("_regime" if form == "regime" else "")
    N = 200
    d = pf_draws(0, N, 1, 80, 8.0, 1, len(tr.h.ist), 200 if order == 2 else 1)
    for name, data in (("full", Y), ("gaps", Z)):
        res = regime_particle_filter(tr, data, R, np.eye(1), N, 0, obs_rows=rows)
        nkout[f"{tag}_{name}"] = dict(Y=data, R=R, loglik=res.log_likelihood, lik=res.lik, ess=res.ess, share=res.binding_share,
                                      total=tr.total(res.filtered.T).T, exact=_exact(tr, rows, data, R, 0.006),
                                      binding=B.astype(float))
    nkout[f"{tag}_draws"] = d
savemat(OUT / "pf_nk.mat", nkout, do_compression=True)

# ------------------------------------------------------------------------------------------------ NKM
m = load(REF / "occest_nkm.mod")
ref = loadmat(REF / "occest_nkm_lik.mat", squeeze_me=True)
data, X = np.atleast_2d(ref["data"].T).T, np.atleast_2d(ref["X"])


def est(nobs, data_=None, me=0.05, **kw):
    d = data if data_ is None else data_
    e = OccbinEstimation(m, data={v: d[:, j] for j, v in enumerate(m.varobs)}, nobs=nobs, first_obs=1, **kw)
    e._H0 = np.diag(me * np.nanvar(data, axis=0))
    return e, (X[:, 0] if X.shape[0] == e.n else X[0])


gaps = data.copy()
gaps[::4, 0] = np.nan
gaps[10:13] = np.nan
out = dict(me=0.05, gaps=gaps)
nx, p = m.exo_nbr if hasattr(m, "exo_nbr") else len(m.exo_names), len(m.varobs)

# particle filter
for tag, order, form, d_ in (("pf_o1", 1, "lcp", data), ("pf_o2", 2, "lcp", gaps), ("pf_o2_regime", 2, "regime", data),
                             ("pf_o1_regime_gaps", 1, "regime", gaps)):
    N, T = 100, 40
    e, th = est(T, d_, obc_filter="particle", obc_method="news", obc_order=order, obc_formulation=form, obc_pf_particles=N)
    res = e.run_filter(th)
    ns, k = len(res.transition.h.ist), nx
    out[tag] = dict(loglik=res.log_likelihood, lik=-res.lik, ess=res.ess, share=res.binding_share,
                    total=res.transition.total(res.filtered.T).T, failed=res.failed_members)
    out[f"pf_draws_o{order}"] = pf_draws(0, N, k, T, 8.0, nx, ns, 200 if order == 2 else 1)

# ensemble filter and smoother
base = dict(obc_filter="enkf", obc_method="news", obc_enkf_members=60)
cases = (("enkf_o1", dict(obc_formulation="lcp"), data), ("enkf_o2", dict(obc_order=2, obc_formulation="lcp"), gaps),
         ("enkf_o1_regime", dict(obc_formulation="regime"), data),
         ("enkf_o1_perturbed", dict(obc_formulation="lcp", obc_enkf_update="perturbed"), gaps),
         ("enkf_o1_unbiased", dict(obc_formulation="lcp", obc_enkf_unbiased=True, obc_enkf_clip=3.0, obc_enkf_burnin=5), data),
         ("enkf_o2_importance", dict(obc_order=2, obc_formulation="lcp", obc_enkf_density="importance"), data),
         ("enkf_occbin", dict(obc_method="occbin"), data))
for tag, kw, d_ in cases:
    T = 30
    e, th = est(T, d_, **dict(base, **kw))
    res = e.run_filter(th)
    sm = e.smoother(th)
    ns = len(res.transition.h.ist) if hasattr(res.transition, "h") else res.transition.sv.size
    burn = 200 + kw.get("obc_enkf_burnin", 0) + 1 if kw.get("obc_order", 1) == 2 else 1 + kw.get("obc_enkf_burnin", 0)
    out[tag] = dict(loglik=res.log_likelihood, lik=res.lik, smoothed=sm.smoothed, shocks=sm.shocks, std=sm.smoothed_std,
                    updated=sm.updated, predicted=sm.filtered, gap=sm.replay_gap,
                    share=res.binding_share if res.binding_share is not None else np.zeros(0), failed=res.failed_members)
    key = f"enkf_draws_o{kw.get('obc_order', 1)}"
    old = out.get(key)
    new = enkf_draws(e, T, nx, p, ns, nx, burn)
    if old is None or new["burnin"].shape[2] > old["burnin"].shape[2]:    # the longest burn-in serves every case
        out[key] = new
savemat(OUT / "nkm.mat", out, do_compression=True)

# ------------------------------------------------------------------------- filter_algorithm = enkf, smooth second order
from pydyn import estimation, enkf_estimation as ee                                                      # noqa: E402
from pydyn.nonlinear_estimation import NonlinearEstimation                                                # noqa: E402

rbc = load(REF / "nl_rbc.mod")
shutil.copy(REF / "nl_rbc_data.m", Path(tempfile.gettempdir()) / "nl_rbc_data.m")
table = estimation.read_m_data(Path(tempfile.gettempdir()) / "nl_rbc_data.m")
Y = np.column_stack([table[v] for v in rbc.varobs]).astype(float)[:30]


def rbc_est(Y):
    e = NonlinearEstimation(rbc, data={v: Y[:, j] for j, v in enumerate(rbc.varobs)}, nobs=30, first_obs=1,
                            filter_algorithm="enkf", enkf_members=60)
    th = np.array(e.x0)
    for v in rbc.varobs:
        th[list(e.names).index(f"stderr {v}")] = 0.01
    return e, th


e, th = rbc_est(Y)
tr, _, H, Q, ys = ee.smooth_problem(e, th)
obs = np.array([rbc._ie[v] for v in rbc.varobs])
rng = np.random.default_rng(0)
x = tr.initial(en.Draws(en.settings(dict(members=20), "")))[:, :1]
for t in range(30):
    x, _ = tr.step(x, en.sym_root(Q) @ rng.standard_normal((1, 1)))
    Y[t] = tr.total(x)[obs, 0] + ys[obs] + 0.01 * rng.standard_normal(len(obs))
Y[::3, 1] = np.nan
Y[7] = np.nan
e, th = rbc_est(Y)
tr, Yd, H, Q, ys = ee.smooth_problem(e, th)
ll = e.log_likelihood(th)
sm = e.smoother(th)
ns, k = len(tr.ist), tr.n_exo
savemat(OUT / "rbc.mat", dict(Y=Y, theta=th, loglik=ll, smoothed=sm.smoothed, shocks=sm.shocks,
                              draws=enkf_draws(e, 30, k, len(rbc.varobs), ns, k, 200)), do_compression=True)
print("rbc", ll, (OUT / "rbc.mat").stat().st_size)

for f in ("pf_nk.mat", "nkm.mat"):
    print(f, (OUT / f).stat().st_size)
for k_, v in nkout.items():
    if "draws" not in k_:
        print(k_, v["loglik"], v["exact"])
for k_, v in out.items():
    if isinstance(v, dict) and "loglik" in v:
        print(k_, v["loglik"], v["failed"])
