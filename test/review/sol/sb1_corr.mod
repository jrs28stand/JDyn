@#include "rbc.inc"
shocks; corr e,u=0.5; end;
stoch_simul(order=1,irf=5,nograph);
shocks; var e; stderr 0; end;
stoch_simul(order=1,irf=5,nograph);
