var c k a; varexo e; parameters alpha beta delta rho abar;
alpha=0.33; beta=0.99; delta=0.025; rho=0.9; abar=2;
model; c^(-1) = beta*c(+1)^(-1)*(alpha*a(+1)*k^(alpha-1)+1-delta); k = a*k(-1)^alpha - c + (1-delta)*k(-1); a = abar^(1-rho)*a(-1)^rho*exp(e); end;
shocks; var e; stderr 0.01; end;
initval; k=80; c=6.5; a=2; e=0; end;
stoch_simul(order=1,loglinear,irf=2,nograph);
alpha=0.34;
stoch_simul(order=1,loglinear,irf=2,nograph);

