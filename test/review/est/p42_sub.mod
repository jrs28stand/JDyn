@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=100,mh_nblocks=1,mh_drop=0.3,sub_draws=20,mh_jscale=0.5,moments_varendo,nodiagnostic,nograph) yo;
estimation(datafile=d,mode_compute=4,mh_replic=0,load_mh_file,mh_nblocks=1,mh_drop=0.6,sub_draws=20,mh_jscale=0.5,moments_varendo,nodiagnostic,nograph) yo;
oo_.r=rand(3,1);
