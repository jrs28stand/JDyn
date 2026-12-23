@#include "base.inc"
varobs yo p;
@#include "ep.inc"
M_.H = diag([0.01 0.02]);
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
