@#include "rbc.inc"
shocks; corr e,u=1; end;
stoch_simul(order=1,irf=2,conditional_variance_decomposition=[1 4],nograph);
