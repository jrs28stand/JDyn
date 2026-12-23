@#include "rbc.inc"
stoch_simul(order=1,irf=5,nograph);
forecast(periods=8,nograph);
stoch_simul(order=1,irf=3,nograph);
