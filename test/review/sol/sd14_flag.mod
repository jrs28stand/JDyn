@#include "rbc.inc"
M_.Sigma_e(1,2)=0.00006; M_.Sigma_e(2,1)=0.00006; M_.sigma_e_is_diagonal=false;
stoch_simul(order=1,irf=0,conditional_variance_decomposition=[1 4],noprint,nograph) y c z;
oo_.f=M_.sigma_e_is_diagonal;
