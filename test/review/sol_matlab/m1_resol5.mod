@#include "hdr2.inc"
stoch_simul(order=1,irf=0,noprint,nograph) c;
M2=M_; O2=options_; O2.order=1;
M2.params(4)=NaN;
[dr,info,par]=resol(0,M2,O2,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
oo_.i5=info(1);
