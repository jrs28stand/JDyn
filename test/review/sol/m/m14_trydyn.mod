@#include "hdr2.inc"
rho=1.2;
try
stoch_simul(order=1,irf=0,nograph);
oo_.z1=1;
catch
oo_.z1=2;
end
rho=0.8;
try
[info,oo2]=stoch_simul(M_,options_,oo_,{'c'}); oo_.z2=info;
O2=options_; O2.hp_filter=1600; O2.one_sided_hp_filter=1600; [info,oo2]=stoch_simul(M_,O2,oo_,{'c'});
catch e
oo_.z3=e.message;
end
