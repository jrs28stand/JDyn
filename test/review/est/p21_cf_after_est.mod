@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
estimated_params_init; ra, 0.5; end;
shocks; var ea; stderr 0.5; end;
fy=0.4;
conditional_forecast_paths; var p; periods 1,2,3; values 0.1,0.2,0.1; end;
conditional_forecast(parameter_set=posterior_mode,controlled_varexo=(er),periods=6,replic=200);
