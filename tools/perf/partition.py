#!/usr/bin/env python3
"""Evaluate a candidate package partition against the static file graph: prints, per package, lines of code and the
back-edges (uses of names defined in a package that must come LATER in dependency order) = cross-package cycles to cut.
Usage: partition.py [--names]"""
import json, subprocess, os, sys, re
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..", "..", "src")
subprocess.run([sys.executable, os.path.join(here, "depgraph.py"), "--json", "/tmp/dep.json"], check=True)
dep = json.load(open("/tmp/dep.json"))
PKGS = [  # in dependency order
 ("Core", """matlab/values matlab/parser matlab/builtins matlab/builtins_extra matlab/builtins_parity4 matlab/nd matlab/charmat matlab/rng matlab/interp matlab/extern
   matlab/dates matlab/dseries matlab/objects matlab/graphics octave_rng model matlab/session option_policy model_functions dmperm steady steady_algos homotopy perturbation
   simulate korder fft moments moments_order3 seeds external varexo_det epilogue pac priors kalman""".split()),
 ("Filters", "heteroskedastic nonlinear_filters occbin fminsearch_octave occbin_filter sobol occbin_forecast".split()),
 ("Estimation", """estimation nonlinear_estimation optimizers smoother shock_decomposition dsge_var identification mh_files samplers mcmc_driver smc posterior posterior_forecast
   posterior_moments mcmc_diagnostics pac_estimate occbin_estimation forecast""".split()),
 ("Policy", "perfect_foresight optimal_policy extended_path backward pf_functions".split()),
 ("Plots", "figures plotting plots_decomp plots_estimation plots_occbin plots_forecast".split()),
 ("JDyn", "results results_policy results_parity2 results_shockdec results_estimation estimation_internals posterior_stage mcmc_stage plots_hooks matlab_driver".split()),
]
pk = {}
for i, (n, fs) in enumerate(PKGS):
    for f in fs: pk[f + ".jl"] = i
allfiles = set(dep)
missing = sorted(allfiles - set(pk)); extra = sorted(set(pk) - allfiles)
if missing or extra: print("UNASSIGNED:", missing, "UNKNOWN:", extra)
lines = {f: sum(1 for _ in open(os.path.join(root, f))) for f in allfiles}
for i, (n, fs) in enumerate(PKGS):
    print(f"{n:11s} files={len(fs):3d} lines={sum(lines.get(f+'.jl',0) for f in fs):6d}")
back = {}
for f, es in dep.items():
    for g, ns in es.items():
        if f in pk and g in pk and pk[g] > pk[f]:
            back.setdefault((PKGS[pk[f]][0], PKGS[pk[g]][0]), []).append((f, g, ns))
print("\nBACK-EDGES (package uses a name defined in a later package):")
tot = 0
for (a, b), L in sorted(back.items()):
    n = sum(len(x[2]) for x in L); tot += n
    print(f"  {a} -> {b}: {len(L)} file pairs, {n} names")
    if "--names" in sys.argv:
        for f, g, ns in L: print(f"      {f} -> {g}: {', '.join(ns[:8])}")
print("total back-edge names:", tot)
