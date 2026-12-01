#!/usr/bin/env python3
"""Experiment E5 (applied to a SCRATCH COPY of the repo, never to src/ of the clone): wrap the feature calls in
results.jl:_run_in_place! in Base.invokelatest so that inference of dynare()'s call tree stops at the statement dispatch.
usage: hubcut_patch.py <copy>/src/results.jl"""
import re, sys
p = sys.argv[1]; s = open(p).read()
i = s.index('function _run_in_place!'); j = s.index('\nend\n', i); body = s[i:j]
names = ['perfect_foresight_setup!','perfect_foresight_solver!','_perfect_foresight_wee_setup!','_perfect_foresight_wee!','ramsey_policy!','discretionary_policy!','evaluate_planner_objective!','osr!','_extended_path_statement!','occbin_solver!','occbin_write_regimes!','_estimation!','_calib_smoother!','_forecast_statement!','_identification_statement!','_p2_statement!','_cf_paths_statement!','_ramsey_model_statement!','_plot_statement!','_statement_figures!']
for nm in names:
    body = re.sub(r'(?<![A-Za-z_!.])' + re.escape(nm) + r'\(', 'Base.invokelatest(' + nm + ', ', body)
open(p, 'w').write(s[:i] + body + s[j:])
