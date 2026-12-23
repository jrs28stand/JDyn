var y; varexo e; parameters r t; t=0.4; r=0.5;
change_type(var) t;
model; y=r*y(-1)+e; t=0.4*y+0.1; end;
shocks; var e; stderr 0.1; end; steady; stoch_simul(order=1,irf=2,nograph);
