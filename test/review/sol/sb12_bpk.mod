@#include "rbc.inc"
options_.bandpass.K=24;
stoch_simul(order=1,irf=0,periods=300,bandpass_filter=[6 32],nograph);
