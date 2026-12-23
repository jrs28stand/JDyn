@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=100,mh_nblocks=1,mh_jscale=0.5,dirname=two,nodiagnostic,nograph) yo;
estimation(datafile=d,mode_compute=0,mode_file='two/Output/p45_mode_file_mode',mh_replic=100,mh_nblocks=1,mh_jscale=0.5,dirname=three,mh_initialize_from_previous_mcmc,mh_initialize_from_previous_mcmc_record='two/metropolis/p45_mode_file_mh_history_0.mat',mh_initialize_from_previous_mcmc_prior='two/prior/definition.mat',nodiagnostic,nograph) yo;
oo_.dn=double(M_.dname);
