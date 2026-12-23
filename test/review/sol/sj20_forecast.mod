@#include "rbc.inc"
stoch_simul(order=1,irf=0,nograph);
forecast(periods=4,nograph);
if M_.params(1)>0.2, M_.params(3)=0.11; end
model_diagnostics;
del=del+0.01;
steady;
stoch_simul(order=1,irf=2,nograph);
