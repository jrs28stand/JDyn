@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,nobs=[60 65 70 80],nograph) yo;
oo_.r60=oo_recursive_{60}.posterior_mode; oo_.r70=oo_recursive_{70}.posterior_mode; oo_.r80=oo_recursive_{80}.posterior.optimization.optimization_info.iterations;
oo_.f=exist('p26_recursive_65/Output/p26_recursive_mode.mat','file');
