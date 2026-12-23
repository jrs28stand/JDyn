@#include "rbc.inc"
stoch_simul(order=1,irf=0,hp_filter=1600,nograph);
stoch_simul(order=1,irf=0,bandpass_filter=[6 32],nograph);
