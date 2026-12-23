var c y k z; varexo e; parameters alp bet del rho; alp=0.33; bet=0.99; del=0.025; rho=0.9;
model; 1/c = bet/c(+1)*(alp*exp(z(+1))*k^(alp-1)+1-del); y=exp(z)*k(-1)^alp; k=y-c+(1-del)*k(-1); z=rho*z(-1)+e; end;
steady; check; shocks; var e; stderr 0.01; end;
stoch_simul(order=1,irf=0,noprint);
