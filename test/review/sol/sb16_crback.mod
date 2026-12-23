var y k; varexo e; parameters r; r=0.5;
model; y=r*y(-1)+e; k=0.3*y+0.2*k(-1); end;
shocks; var e; stderr 0.1; end;
steady; stoch_simul(order=1,dr=cycle_reduction,irf=2,nograph);
