@#include "rbc.inc"
stoch_simul(order=1,irf=0,periods=300,hp_filter=1600,nograph);
stoch_simul(order=1,irf=0,periods=300,bandpass_filter=[6 32],nograph);
