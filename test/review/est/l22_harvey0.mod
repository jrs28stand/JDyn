@#include "base.inc"
varobs yo p;
options_.lik_init=2; options_.Harvey_scale_factor=0;
calib_smoother(datafile=d) yo p;
