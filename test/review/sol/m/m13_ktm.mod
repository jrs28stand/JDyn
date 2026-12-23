@#include "hdr2.inc"
stoch_simul(order=1,irf=0,noprint,nograph) c;
[A,B]=kalman_transition_matrix(oo_.dr,(1:3)',1:2);
oo_.A=A; oo_.B=B;
C=kalman_transition_matrix(oo_.dr,(2:3)',1:2); oo_.C=C;
