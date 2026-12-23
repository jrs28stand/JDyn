@#include "hdrl.inc"
stoch_simul(order=1,irf=4,noprint,nograph) y;
zz=helperfn(0.9,M_,oo_,options_);
oo_.zz=[zz M_.params' options_.irf];
