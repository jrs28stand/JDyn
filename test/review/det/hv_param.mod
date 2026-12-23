var y z; varexo e; parameters r h; r=0.7; h=1;
model; y=0.5*y(-1)+z; z=r*z(-1)+e; end;
steady; shocks; var e; stderr 0.01; end;
histval; y(0)=h; z(0)=2*r; end;
h=5; r=0.1;
stoch_simul(order=1,irf=0,periods=120,noprint);
forecast(periods=4) y z;
