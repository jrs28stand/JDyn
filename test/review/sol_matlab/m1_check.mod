@#include "hdr2.inc"
stoch_simul(order=1,irf=4,noprint,nograph) c;
M2=M_; M2.params(4)=0.5; O2=options_; O2.noprint=1;
[ev,res,info]=check(M2,O2,oo_); oo_.z1=ev; oo_.z2=double(res); oo_.z3=info;
M2.params(4)=1.2;
[ev,res,info]=check(M2,O2,oo_); oo_.z4=ev; oo_.z5=double(res); oo_.z6=info;
oo_.z7=[M_.params' numel(oo_.dr.eigval)];
