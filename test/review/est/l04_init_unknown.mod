@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimated_params_init; ra, 0.75; b, 0.98; end;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
