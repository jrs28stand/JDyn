@#include "base.inc"
varobs yo p;
heteroskedastic_shocks; var ea; periods 5:10; values 3; var eu; periods 3; values 2; end;
data(file='dq.csv',first_obs=2001Q1);
@#include "ep.inc"
estimation(mode_compute=4,mh_replic=0,heteroskedastic_filter,nograph) yo p;
