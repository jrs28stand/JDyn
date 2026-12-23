var y c; varexo e u; parameters a; a=0.3;
model; exp(y)=1+a*exp(c)+e; c=0.5*y+u; end;
initval; y=0.5; c=0.2; end; steady;
shocks; var e; stderr 0.01; var u; stderr 0.01; end;
stoch_simul(order=3,irf=2,nograph);
