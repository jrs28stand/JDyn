@#include "hdrl.inc"
stoch_simul(order=1,irf=4,noprint,nograph) y;
M2=M_; M2.params(1)=0.9; M2.Sigma_e=4; O2=options_; O2.irf=2;
[info,oo2,O3,M3]=stoch_simul(M2,O2,oo_,{'k'});
oo_.zz=oo2; oo_.z1=[M_.params' M_.Sigma_e options_.irf numel(info) info(1)]; oo_.z2=[M3.params' M3.Sigma_e O3.irf O2.irf];
stoch_simul(order=1,irf=3,noprint,nograph) k;
