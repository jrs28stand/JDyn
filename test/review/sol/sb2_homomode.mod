var y c k z; varexo e u; parameters alp bet del rho; alp=0.3; bet=0.99; del=0.1; rho=0.8;
model; 1/c=bet/c(+1)*(alp*exp(z(+1))*k^(alp-1)+1-del); c+k=exp(z)*k(-1)^alp+(1-del)*k(-1); y=exp(z)*k(-1)^alp; z=rho*z(-1)+e+0.5*u; end;
initval; k=3; y=1.4; c=1.1; z=0; end;
homotopy_setup; alp, 0.3, 0.36; end;
steady(homotopy_mode=1,homotopy_steps=5);
alp=0.25;
steady;
