@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,optim=('InitialInverseHessian','(diag([1e-3,1e-3,1e-2,1e-2,1e-3]))','MaxIter',12),nograph) yo;
