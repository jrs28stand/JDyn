@#include "hdrl.inc"
verbatim;
try
 m=containers.Map(); M_.params(1)=0.7;
catch
 M_.params(1)=0.9;
end
end;
stoch_simul(order=1,irf=2,nograph);
