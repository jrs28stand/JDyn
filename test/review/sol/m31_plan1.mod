var y k p; varexo e u; parameters r s; r=0.5; s=0.9;
model(linear); y=r*y(-1)+e; k=0.3*y+0.2*k(-1)+0.1*k(+1); p=p(-1)+u; end;
shocks; var e; stderr 1; var u; stderr 1; end;
optim_weights; y 1; end; osr_params r;
planner_objective(y^2+k^2+p);
osr(order=1,irf=0,nograph,opt_algo=9) y;
