@#include "base.inc"
varobs yo p;
@#include "ep.inc"
calib_smoother(datafile=d) yo p;
conditional_forecast_paths; var p; periods 1,2,3; values 0.1,0.2,0.1; end;
conditional_forecast(parameter_set=calibration,controlled_varexo=(er),periods=6,replic=200,conf_sig=0.8) yo p;
