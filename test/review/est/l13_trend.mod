@#include "base.inc"
varobs yo p;
parameters g1; g1=0.01;
observation_trends; yo (g1); end;
data(file='dq.csv',first_obs=2001Q1);
@#include "ep.inc"
estimation(mode_compute=4,mh_replic=0,forecast=3,nograph) yo p;
calib_smoother yo p;
