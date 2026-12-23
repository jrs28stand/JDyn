@#include "rbc.inc"
varobs y c;
shocks; var y; stderr 0.02; end;
stoch_simul(order=1,irf=0,periods=300,drop=50,noprint,nograph) y c z;
oo_.r=randn(2,1);
