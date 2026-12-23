@#include "base.inc"
varobs yo p;
shock_decomposition(datafile=d,parameter_set=calibration,nograph) yo;
oo_.before=size(oo_.shock_decomposition);
squeeze_shock_decomposition yo p;
