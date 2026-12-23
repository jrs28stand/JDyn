var y pie r; varexo e_y e_i; parameters delta sigma alpha kappa gammarr gammax0 gammac0 w q;
delta=0.44; kappa=0.18; alpha=0.48; sigma=-0.06; gammarr=0; gammax0=0.2; gammac0=1.5; w=2; q=0.63;
model(linear); y=delta*y(-1)+(1-delta)*y(+1)+sigma*(r-pie(+1))+e_y; pie=alpha*pie(-1)+(1-alpha)*pie(+1)+kappa*y+e_i; r=gammax0*y(-1)+gammac0*pie(-1)+gammarr*r(-1); end;
shocks; var e_y; stderr q; var e_i; stderr 0.4; end;
optim_weights; pie w; y 1; y,pie w/10; end;
osr_params gammax0 gammac0;
osr_params_bounds; gammac0, w/2, 2*w; end;
w=7; q=0.1;
osr(order=1,irf=2,nograph,opt_algo=1) y pie;
