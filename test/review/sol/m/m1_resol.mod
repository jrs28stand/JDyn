@#include "hdr2.inc"
stoch_simul(order=2,irf=0,noprint,nograph) c;
M2=M_; M2.params(1)=0.4; O2=options_; O2.order=1;
[dr,info,par]=resol(0,M2,O2,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
oo_.d1=dr; oo_.i1=info; oo_.p1=par;
O2.order=2;
[dr,info,par]=resol(0,M2,O2,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
oo_.d2=dr; oo_.i2=info; oo_.p2=par;
O2.order=1; O2.qz_criterium=1+1e-6; M2.params(4)=1.2;
[dr,info,par]=resol(0,M2,O2,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
oo_.i3=info; oo_.p3=par; oo_.n3=numel(fieldnames(dr));
[dr,info]=resol(1,M_,O2,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
oo_.d4=dr; oo_.i4=info;
M2.params(4)=0.8; M2.params(1)=NaN;
[dr,info,par]=resol(0,M2,O2,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
oo_.i6=info(1);
