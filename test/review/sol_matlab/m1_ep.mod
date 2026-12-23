@#include "hdr2.inc"
E2=0.01*[1;0;-1;0.5;0]; M2=M_; M2.params(4)=0.5; O2=options_;

O2.ep.innovation_distribution='gaussian';
[ts,oo3]=extended_path(oo_.steady_state*1.01,5,E2,O2,M2,oo_); oo_.z3=oo3.endo_simul; oo_.z4=M_.params;
