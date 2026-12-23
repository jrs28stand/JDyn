@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=dmiss,mode_compute=4,mh_replic=0,nograph,endogenous_prior) yo;
