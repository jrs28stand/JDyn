@#include "base.inc"
varobs yo p;
@#include "ep.inc"
options_.estimation.moments_posterior_density.gridpoints=256;
options_.estimation.moments_posterior_density.kernel_function='gaussian'; options_.estimation.moments_posterior_density.bandwidth=-1;
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,smoother,forecast=3,nodiagnostic,nograph) yo;
