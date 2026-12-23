var y x; varexo e; parameters r; r=0.5;
model; y=r*y(-1)+e; x=0.2*x(-1)+y(-2); end;
steady; shocks; var e; stderr 0.1; end;
histval; y(0)=r; end;
r=0.6;
shocks; var e; stderr r; end;
r=0.7;
histval; x(0)=r; end;
stoch_simul(order=1,irf=0,periods=20,nograph);
