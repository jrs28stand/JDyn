# analytic progress log (branch analytic from main 815a74c)

Task (Jacob, 9 Dec 07:25/07:45, agreed with pydyn; supersedes the 2 Dec decision): port Dynare 7.2's analytic derivatives
Octave-exactly, including the analytic Hessian (`analytic_Hessian='full'`), so that `analytic_derivation` is fully analytic.
Rules: /home/claude/work/tools/docs/round4-common-rules.md. Runner /tmp/jr-analytic; acceptance ACCEPT_TAG=analytic,
out /home/claude/accept_analytic.

Octave reference harness: /tmp/ana/dyn (Dynare 7.2 tree, matlab/ copied and traced: dsge_likelihood.m is a wrapper around
dsge_likelihood_orig.m that saves every evaluation to $AD_DUMP/ad_NNNNN.mat (x, fval, info, DLIK, Hess, the analytic_deriv_info
cell ADI, Pstar, and get_perturbation_params_derivs's intermediates PPD) and a line per call to calls.txt); run with
/tmp/ana/octrun.sh <dir> <modbase> <dumpdir>.

## Stage 1: first-order analytic derivatives
Status: in progress.

## Stage 2: analytic Hessian
Status: not started.
