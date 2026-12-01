#!/usr/bin/env python3
"""Build the first-call case models in /tmp/perfmods (see docs/BUILD_PERF.md section 1)."""
import os, shutil
T = "/root/ref/dynare-7.2/tests"; D = "/tmp/perfmods"; os.makedirs(D, exist_ok=True)
shutil.copy(T + "/fs2000/fsdat_simul.m", D)
shutil.copy(os.path.join(os.path.dirname(__file__), "..", "..", "src/precompile_fixture/w.mod"), D)
s = open(T + "/minimal_state_space_system/sw_minimal.mod").read().replace("stoch_simul(order=1,irf=0,periods=0);", "stoch_simul(order=1,irf=0,periods=0,nograph);")
open(D + "/sw_minimal.mod", "w").write(s)
s = open(T + "/fs2000/fs2000.mod").read(); i = s.index("estimated_params;"); head = s[:i]
open(D + "/fs_o1.mod", "w").write(head + "\nstoch_simul(order=1,irf=10,nograph);\n")
open(D + "/fs_o2.mod", "w").write(head + "\nstoch_simul(order=2,irf=10,nograph);\n")
est = s[i:]; est = est[:est.index("estimation(")]
open(D + "/fs_est.mod", "w").write(head + est + "\nestimation(order=1,datafile=fsdat_simul,nobs=192,loglinear,mh_replic=0,mode_compute=4,nograph,nodisplay);\n")
w = open(D + "/w.mod").read().replace("stoch_simul(order=1, irf=10, periods=300, hp_filter=1600, nograph);\nstoch_simul(order=1, irf=10, nograph);", "stoch_simul(order=2, irf=10, nograph);")
open(D + "/w_o2.mod", "w").write(w)
