@#include "hdr2.inc"
verbatim;
M_.params(1)=0.3;
steady;
oo_.z1=oo_.steady_state;
for i=1:2, M_.params(1)=M_.params(1)+0.01; steady; end
if M_.params(1)>0.3
  oo_.dr.eigval=check(M_,options_,oo_);
end
end;
oo_.z2=oo_.steady_state;
