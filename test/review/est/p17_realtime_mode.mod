@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,nobs=75,lik_init=2,mode_compute=4,mh_replic=0,nograph) yo;
realtime_shock_decomposition(parameter_set=posterior_mode,forecast=3,save_realtime=[73 74],fast_realtime=74,nograph) yo;
squeeze_shock_decomposition p yo;
