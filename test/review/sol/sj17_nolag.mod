var y c; varexo e u; parameters a; a=0.3;
model; y=a*c+e; c=0.5*y+u; end;
initval; y=0; c=0; end; steady;
shocks; var e; stderr 0.1; var u; stderr 0.2; end;
stoch_simul(order=1,irf=2,periods=200,nograph);
