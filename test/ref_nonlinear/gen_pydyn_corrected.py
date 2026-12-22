# pydyn's corrected nonlinear filters on two random second-order models with gaps in the data: the reference of
# test/test_nonlinear_corrected.jl for the agreement of the two ports. Both sides draw Octave's numbers (seed 0), so the
# simulation filters are compared draw for draw. Run from the pydyn repository's parent with PYTHONPATH=<pydyn>:<pydyn>/tests:
#     python gen_pydyn_corrected.py pydyn_corrected.mat
import sys
import warnings

import numpy as np
from scipy.io import savemat

import nlf_reference as R
from pydyn import nonlinear_filters as nlf
from pydyn.octave_rng import make_stream

warnings.simplefilter("ignore")
CASES = [("sis", {}), ("sis", {"resampling": "generic"}), ("sis", {"pruning": True}), ("sis", {"resampling_method": "smooth"}),
         ("sis", {"resampling_method": "stratified"}), ("sis", {"resampling": "none"}),
         ("apf", {}), ("apf", {"pruning": True}), ("apf", {"resampling": "generic"}),
         ("cpf", {}), ("cpf", {"proposal_approximation": "cubature"}), ("cpf", {"proposal_approximation": "montecarlo"}),
         ("cpf", {"cpf_weights": "murrayjonesparslow"}),
         ("cpf", {"cpf_weights": "murrayjonesparslow", "proposal_approximation": "cubature"}),
         ("cpf", {"resampling_method": "smooth"}),
         ("gf", {}), ("gf", {"proposal_approximation": "cubature", "distribution_approximation": "cubature"}),
         ("gf", {"distribution_approximation": "montecarlo"}),
         ("gf", {"proposal_approximation": "montecarlo", "distribution_approximation": "montecarlo"}),
         ("nlkf", {}), ("nlkf", {"proposal_approximation": "cubature"}), ("nlkf", {"unscented_alpha": 0.5}),
         ("nlkf", {"proposal_approximation": "montecarlo"}),
         ("gmf", {}), ("gmf", {"mixture_state_variables": 3, "proposal_approximation": "cubature"}),
         ("gmf", {"mixture_structural_shocks": 0, "distribution_approximation": "montecarlo"})]

out = {}
# (states, shocks, observables, seed, me, correlated, curvature)
for k, (n, q, p, seed, me, corr, curv) in enumerate([(3, 2, 2, 12, 0.4, False, 0.1), (4, 2, 3, 5, 0.2, True, 0.05)]):
    m = R.make(n, q, p, seed, me, corr, curvature=curv)
    rf = m.reduced_form()
    ss = 1.0 + 0.3 * np.arange(n + p)                              # a steady state away from zero
    rf.steadystate, rf.constant = ss, ss + m.c
    rf.state_variables_steady_state, rf.StateVectorMean = ss[:n], rf.constant[:n].copy()
    Y = R.gaps(R.simulate(m, 40, np.random.default_rng(4)), "mixed", 3) + ss[n:, None]
    d = {"ghx": rf.ghx, "ghu": rf.ghu, "ghxx": rf.ghxx, "ghuu": rf.ghuu, "ghxu": rf.ghxu, "ghs2": rf.ghs2, "steadystate": ss,
         "constant": rf.constant, "Q": rf.Q, "H": rf.H, "P0": rf.StateVectorVariance, "Y": Y, "n": n}
    for c, (name, kw) in enumerate(CASES):
        opts = nlf.ParticleOptions(filter_algorithm=name, number_of_particles=200, **kw)
        LIK, lik = nlf.FILTERS[name](rf, Y, 1, opts, make_stream("octave", 0))
        d[f"lik{c}"] = lik
        print(k, name, kw, LIK)
    out[f"model{k}"] = d
out["names"] = np.array([name for name, _ in CASES], dtype=object)
out["options"] = np.array([";".join(f"{a}={b}" for a, b in kw.items()) for _, kw in CASES], dtype=object)
# the whitened smooth resampling on its own, same particles and weights (also with two nearly collinear states)
from pydyn.nonlinear_filters_corrected import whitened_smooth_resampling

r = np.random.default_rng(1)
for k, L in enumerate((np.array([[1.0, 0, 0], [0.9, 0.4, 0], [0.2, 0.1, 1e-3]]), np.array([[1.0, 0], [1.0, 1e-5]]))):
    X = r.standard_normal((200, len(L))) @ L.T + 3.0
    w = np.exp(-2.0 * (X[:, 0] - 3.5) ** 2)
    out[f"smooth{k}"] = {"X": X, "w": w / w.sum(), "Z": whitened_smooth_resampling(X, w / w.sum(), make_stream("octave", 0))}
savemat(sys.argv[1], out, oned_as="column")
