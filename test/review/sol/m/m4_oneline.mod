@#include "hdr2.inc"
x=1; steady;
M_.params(1)=0.3; steady; oo_.z1=1;
for i=1:2, set_param_value('alp',0.3+i/100); steady; end
