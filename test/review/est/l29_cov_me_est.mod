@#include "base.inc"
varobs yo p;
shocks; var yo; stderr 0.1; var p; stderr 0.15; var yo, p = 0.006; end;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo p;
stoch_simul(order=1,irf=0,nograph,contemporaneous_correlation) yo p;
