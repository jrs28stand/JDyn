var y c k z; varexo e u; varexo_det g; parameters alp bet del rho; alp=0.33; bet=0.99; del=0.1; rho=0.8;
model; 1/c=bet/c(+1)*(alp*exp(z(+1))*k^(alp-1)+1-del); c+k+g=exp(z)*k(-1)^alp+(1-del)*k(-1); y=exp(z)*k(-1)^alp; z=rho*z(-1)+e+0.5*u; end;
initval; k=3; y=1.4; c=1.1; z=0; g=0; end; steady;
varobs y c;
shocks; var e; stderr 0.01; var u; stderr 0.01; var y; stderr 0.02; var g; periods 2:3; values 0.1; end;
stoch_simul(order=2,irf=0,periods=0,noprint,nograph);
forecast(periods=6,nograph) z y;
