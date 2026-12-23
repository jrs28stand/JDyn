@#include "rbc.inc"
varobs y c z;
shocks; var y; stderr 0.02; var z; stderr 0.01; corr y, z = 0.5; end;
stoch_simul(order=2,irf=0,periods=300,drop=50,noprint,nograph) c z;
oo_.r=randn(2,1);
