@#include "rbc.inc"
shocks; var e, u = 0.00006; end;
stoch_simul(order=1,irf=0,conditional_variance_decomposition=[1 4],noprint,nograph) y c z;
oo_.f=M_.sigma_e_is_diagonal;
