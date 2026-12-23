@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,dirname=aa,nodiagnostic,nograph) yo;
estimation(datafile=d,mode_compute=4,mh_replic=100,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.9,dirname=bb,nodiagnostic,nograph) yo;
estimation(datafile=d,mode_compute=4,mh_replic=0,load_mh_file,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,dirname=aa,nodiagnostic,nograph) yo;
oo_.hasaa=exist('aa/metropolis','dir'); oo_.hasbb=exist('bb/metropolis','dir'); oo_.hasmain=exist('p45_dirname/metropolis','dir'); oo_.hasmode=exist('aa/Output/p45_dirname_mode.mat','file');
