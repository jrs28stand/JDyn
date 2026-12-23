var y pie r; varexo e_y e_i; parameters delta sigma alpha kappa gammarr gammax0 gammac0;
delta=0.44; kappa=0.18; alpha=0.48; sigma=-0.06; gammarr=0; gammax0=0.2; gammac0=1.5;
model; y=delta*y(-1)+(1-delta)*y(+1)+sigma*(r-pie(+1))+e_y; pie=alpha*pie(-1)+(1-alpha)*pie(+1)+kappa*y+0.1*y^2+e_i; r=gammax0*y(-1)+gammac0*pie(-1)+gammarr*r(-1); end;
steady_state_model; y=0; pie=0; r=0; end;
shocks; var e_y; stderr 0.63; var e_i; stderr 0.4; end;
optim_weights; pie 1; y 1; end;
osr_params gammax0 gammac0 gammarr;
osr(order=1,opt_algo=1,irf=0,analytic_derivation,nograph) y pie;
