@#include "rbc.inc"
stoch_simul(order=1,dr=cycle_reduction,irf=0,nograph);
rho=0.5;
forecast(periods=5,nograph);
