@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,nodiagnostic,nograph) yo;
estimation(datafile=d,mode_compute=4,mh_replic=100,mh_nblocks=1,mh_drop=0.6,mh_jscale=0.5,load_mh_file,posterior_sampler_options=('use_mh_covariance_matrix',1),nodiagnostic,nograph) yo;
