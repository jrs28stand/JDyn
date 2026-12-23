var y k; varexo e; parameters r; r=0.5;
model; y=r*y(-1)+e+0.1*y(-1)^2; k=0.3*exp(y)+0.2*k(-1); end;
initval; y=0; k=0.4; end; steady;
shocks; var e; stderr 0.1; end;
stoch_simul(order=1,k_order_solver,irf=2,nograph);
