#!/bin/sh
# Regenerates the exact_*.mat references of test/test_optimizers_exact.jl: Dynare 7.2 under Octave 8.4 (+ optim) with every call of
# fminunc's / cmaes.m's objective recorded. Octave's fminunc.m is copied with a tracing wrapper into a directory ahead of the core
# scripts; cmaes.m is a Dynare routine, so a copy of Dynare's matlab/ tree holds a traced cmaes.m.
#   usage: sh gen_exact_refs.sh        (needs /root/ref/dynare-7.2, /root/ref/stubs, julia with this project; scratch in /tmp/exact_refs)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
W=/tmp/exact_refs; rm -rf $W; mkdir -p $W/shadow $W/dyn
python3 - <<'PY'
import re
W='/tmp/exact_refs'
src=open('/usr/share/octave/8.4.0/m/optimization/fminunc.m').read()
fd=open('/usr/share/octave/8.4.0/m/optimization/private/__fdjac__.m').read(); fd=fd[fd.index('function fjac'):]
src=src.replace('''  if (ischar (fcn))
    fcn = str2func (fcn);
  endif
''','''  if (ischar (fcn))
    fcn = str2func (fcn);
  endif
  fcn0 = fcn;
  fcn = @(x) fmu_trace (fcn0, x);
''',1)
src+='''

function f = fmu_trace (fcn0, x)
  f = fcn0 (x);
  fid = fopen (getenv ("FMU_TRACE"), "a");
  fprintf (fid, "%.17g ", [x(:)', f(1)]); fprintf (fid, "\\n");
  fclose (fid);
endfunction

'''+fd
open(W+'/shadow/fminunc.m','w').write(src)
s=open('/root/ref/dynare-7.2/matlab/optimization/cmaes.m').read()
a="fitness.raw(k) = feval(fitfun, arxvalid(:,k), varargin{:});"
s=s.replace(a, a+"\n                cma_trace(arxvalid(:,k), fitness.raw(k));",1)
b="fitness.hist(1)=feval(fitfun, xmean, varargin{:});"
s=s.replace(b, b+"\n            cma_trace(xmean, fitness.hist(1));",1)
c="""out.solutions.mean.f = ...
            feval(fitfun, xintobounds(xmean, lbounds, ubounds), varargin{:});"""
s=s.replace(c, c+"\n        cma_trace(xintobounds(xmean, lbounds, ubounds), out.solutions.mean.f);",1)
s=s.rstrip()+'''

function cma_trace(x, f)
  fid = fopen (getenv ("CMA_TRACE"), "a");
  fprintf (fid, "%.17g ", [x(:)', f(1)]); fprintf (fid, "\\n");
  fclose (fid);
'''
open(W+'/cmaes_traced.m','w').write(s)
PY
for f in /root/ref/dynare-7.2/*; do b=$(basename $f); [ $b = matlab ] || ln -sfn $f $W/dyn/$b; done
cp -r /root/ref/dynare-7.2/matlab $W/dyn/matlab; cp $W/cmaes_traced.m $W/dyn/matlab/optimization/cmaes.m
# one scratch directory per case; the Octave driver for each (run <name> <mod> <mode> <kind> x <dynare options>; the .mod files read -DMC where they have it)
run() {  # name mod mc kind(est|osr) shadow
  d=$W/$1; mkdir -p $d; cp $HERE/$2 $d/; cp $HERE/*.inc $HERE/../ref_parity5/fsdat_simul.m $d/ 2>/dev/null || true
  cp $HERE/../../../pydyn-latest/reference/est_nk_data.m $d/ 2>/dev/null || cp ${JDYN_REF:-/home/claude/work/pydyn-latest/reference}/est_nk_data.m $d/
  cat > $d/run.m <<M
addpath $W/dyn/matlab
addpath /root/ref/stubs
addpath $W/shadow
dynare ${2%.mod} $6 nograph nolog
if exist('oo_','var') && isfield(oo_,'osr'), r = oo_.osr; save('-v7','ref.mat','r'); else, opt = oo_.posterior.optimization; save('-v7','ref.mat','opt'); end
M
  (cd $d && rm -f trace.txt && FMU_TRACE=$d/trace.txt CMA_TRACE=$d/trace.txt GLIBC_TUNABLES=glibc.rtld.execstack=2 octave --no-gui --quiet run.m > run.log 2>&1)
  julia --project=$HERE/../.. $HERE/pack_exact.jl $1 $d/trace.txt $d/ref.mat $4
}
run nk3 est_opt_nk.mod 3 est x "-DMC=3"
run nk9 est_opt_nk.mod 9 est x "-DMC=9"
run osr3 osr_opt3.mod 3 osr x ""
run osr9 osr_opt9.mod 9 osr x ""
run fs3 fs_opt.mod 3 est x "-DMC=3"
run fs9 fs_opt.mod 9 est x "-DMC=9"
(cd $W && mkdir fs8 && cd fs8 && cp $HERE/fs_opt.mod $HERE/fs2000.common.inc $HERE/../ref_parity5/fsdat_simul.m . && sed "s/dynare fs_opt .*/dynare fs_opt -DMC=8 nograph nolog/" ../fs3/run.m > run.m && GLIBC_TUNABLES=glibc.rtld.execstack=2 octave --no-gui --quiet run.m > run.log 2>&1 && cp ref.mat $HERE/exact_fs8.mat)
(cd $HERE && GLIBC_TUNABLES=glibc.rtld.execstack=2 octave --no-gui --quiet r_exact_linalg.m)
