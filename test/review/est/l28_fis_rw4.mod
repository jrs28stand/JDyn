@#include "base_rw.inc"
varobs yo p;
@#include "ep.inc"
filter_initial_state; a(0)=0.4; tau(0)=0.2; end;
estimation(datafile=d,mode_compute=4,mh_replic=0,diffuse_filter,kalman_algo=4,nograph) yo;
