@#include "hdr2.inc"
ys0=oo_.steady_state;
M2=M_; M2.params(1)=0.4;
[ys,p,info]=evaluate_steady_state(ys0,oo_.exo_steady_state,M2,options_,true); oo_.a1=ys; oo_.a2=p; oo_.a3=info;
M2.params(1)=NaN;
[ys,p,info]=evaluate_steady_state(ys0,oo_.exo_steady_state,M2,options_,true); oo_.b2=numel(p); oo_.b3=info(1);
M2.params(1)=0.33; O2=options_; O2.steady.maxit=2;
[ys,p,info]=evaluate_steady_state([1;30;0],oo_.exo_steady_state,M2,O2,true); oo_.c1=ys; oo_.c3=info;
