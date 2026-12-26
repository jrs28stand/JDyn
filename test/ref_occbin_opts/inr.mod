var y pi r u inot; varexo e_u e_r; parameters bet kap sig phi rho rlb;
bet=0.99; kap=0.1; sig=1; phi=1.5; rho=0.7; rlb=-0.01;
model;
y = y(+1) - sig*(r - pi(+1));
pi = bet*pi(+1) + kap*y + u;
inot = phi*pi + 0.5*inot(-1) + e_r;
u = rho*u(-1) + e_u;
[name='taylor', relax='zlb']
r = inot;
[name='taylor', bind='zlb']
r = rlb;
end;
occbin_constraints;
name 'zlb'; bind inot<rlb; relax inot>rlb;
end;
steady_state_model; y=0; pi=0; r=0; u=0; inot=0; end;
shocks; var e_u; stderr 0.01; var e_r; stderr 0.005; var y; stderr 0.005; var pi; stderr 0.002;  end;
varobs y pi;
estimated_params;
rho, 0.7, beta_pdf, 0.7, 0.1;
end;
options_.occbin.smoother.plot=false;
estimation(datafile='simdata', mode_compute=0, mh_replic=0, nograph, plot_priors=0);
rh(1).regime=[1 0]; rh(1).regimestart=[1 9]; rh(2).regime=[1 0]; rh(2).regimestart=[1 8]; rh(3).regime=0; rh(3).regimestart=1;
rl=rh(3); for q=2:30, rl(q)=rh(3); end; for q=20:23, rl(q).regime=[1 0]; rl(q).regimestart=[1 27-q]; end
O=options_; P0=[0.7;0.5;0.85]; Lk=[];
for i=1:3
x=P0(i);
options_=O; options_.occbin.likelihood.init_regime_history=rh; Lk(1,i)=evaluate_posterior_kernel(x,M_,estim_params_,oo_,options_,bayestopt_);
options_=O; options_.occbin.likelihood.init_binding_indicator=[0;1;1;1;0;0]; Lk(2,i)=evaluate_posterior_kernel(x,M_,estim_params_,oo_,options_,bayestopt_);
options_=O; options_.occbin.likelihood.init_regime_history=rl; options_.occbin.likelihood.first_period_occbin_update=20; Lk(3,i)=evaluate_posterior_kernel(x,M_,estim_params_,oo_,options_,bayestopt_);
end
save('-v7','inr_lk.mat','Lk','P0');
