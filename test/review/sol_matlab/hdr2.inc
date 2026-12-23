var c k z; varexo e; parameters alp bet del rho; alp=0.33; bet=0.99; del=0.1; rho=0.8;
model; 1/c=bet/c(+1)*(alp*exp(z(+1))*k^(alp-1)+1-del); c+k=exp(z)*k(-1)^alp+(1-del)*k(-1); z=rho*z(-1)+e; end;
initval; k=3; c=1.1; z=0; end; steady;
shocks; var e; stderr 0.01; end;
