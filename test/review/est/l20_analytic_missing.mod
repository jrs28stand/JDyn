@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=dmiss,mode_compute=4,mh_replic=0,nograph,analytic_derivation,kalman_algo=2) yo;
