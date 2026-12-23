@#include "rbc.inc"
varobs y c; 
shocks; var y; stderr 0.1; var c; stderr 0.2; corr y,c=0.9; end;
shocks; var c; stderr 0; end;
stoch_simul(order=1,irf=2,nograph);
