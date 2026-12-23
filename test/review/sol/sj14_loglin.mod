var y k; varexo e; parameters r; r=0.5;
model; log(y)=r*log(y(-1))+e+0.1; k=0.3*y+0.2*k(+1)+0.1*k(-1); end;
initval; y=1.2; k=1; end; steady;
shocks; var e; stderr 0.1; end;
stoch_simul(order=2,k_order_solver,irf=2,nograph);
stoch_simul(order=1,loglinear,irf=2,nograph);
