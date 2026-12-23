@#include "base.inc"
varobs yo p;
@#include "ep.inc"
@#if RUN == 1
estimation(datafile=d,mode_compute=4,mh_replic=100,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,moments_varendo,nodiagnostic,nograph) yo;
@#else
estimation(datafile=d,mode_compute=4,mh_replic=0,load_mh_file,mh_nblocks=1,mh_drop=@{DROP},mh_jscale=0.5,moments_varendo,nodiagnostic,nograph) yo;
@#endif
