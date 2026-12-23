var y c; varexo e; varexo_det tau; parameters a; a=0.7;
model; y=a*y(-1)+e+tau; c=0.5*c(-1)+0.3*y+0.1*tau; end;
initval; y=0; c=0; end; steady; shocks; var e; stderr 0.1; var tau; periods 1:3; values 0.05; end;
histval; y(0)=0.3; c(0)=0.1; end;
stoch_simul(order=1,irf=0,noprint);
forecast(periods=5) y c;
