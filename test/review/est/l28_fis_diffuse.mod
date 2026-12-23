@#include "base.inc"
varobs yo p;
@#include "ep.inc"
filter_initial_state; a(0)=0.4; end;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph,diffuse_filter) yo;
