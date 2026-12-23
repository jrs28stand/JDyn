var y k p; varexo e u; parameters r; r=0.5;
model; y=r*y(-1)+e+0.1*y(-1)^2; k=0.3*exp(y)+0.2*k(+1); p=p(-1)+u; end;
initval; y=0; k=0.375; p=0; end; steady;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
stoch_simul(order=2,irf=2,nograph);
