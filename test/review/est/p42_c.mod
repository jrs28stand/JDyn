@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=100,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,moments_varendo,conditional_variance_decomposition=[1 4],nodiagnostic,nograph) yo;
options_.sub_draws=[];
estimation(datafile=d,mode_compute=4,mh_replic=0,load_mh_file,mh_nblocks=1,mh_drop=0.6,mh_jscale=0.5,moments_varendo,conditional_variance_decomposition=[1 4],nodiagnostic,nograph) yo;
oo_.r=rand(3,1);
