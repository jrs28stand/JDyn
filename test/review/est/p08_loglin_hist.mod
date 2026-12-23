var y c; varexo e; parameters r t; r=0.8; t=0.3;
model; log(y)=r*log(y(-1))+e+t*e(-1); c=y^0.5*exp(0.1*e(-2)); end;
steady_state_model; y=1; c=1; end;
shocks; var e; stderr 0.1; end;
histval; y(0)=1.3; e(0)=0.2; e(-1)=0.1; end;
steady;
stoch_simul(loglinear,order=1,periods=20,drop=0,irf=5,nograph);
