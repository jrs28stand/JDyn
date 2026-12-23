@#include "base.inc"
varobs yo p;
calib_smoother(datafile=d) yo;
realtime_shock_decomposition(datafile=d,parameter_set=calibration,presample=70,forecast=4,save_realtime=[75 80],nograph) yo;
