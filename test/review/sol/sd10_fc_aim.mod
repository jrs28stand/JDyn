@#include "rbc.inc"
stoch_simul(order=1,aim_solver,irf=0,noprint,nograph);
options_.forecast_replic=20;
forecast(periods=5,nograph) y c;
