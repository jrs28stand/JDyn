@#include "hdrl.inc"
M2=M_; M2.params(2)=NaN;
[ys,p,info]=evaluate_steady_state([0;0],0,M2,options_,true); oo_.b1=ys; oo_.b3=info(1); oo_.b4=numel(info);
M2.params(2)=3;
[ys,p,info]=evaluate_steady_state([0;0],0,M2,options_,true); oo_.c1=ys; oo_.c2=p; oo_.c3=info;
