var y z q; varexo e; parameters rho a; rho=0.8; a=0.3;
model; exp(y)=exp(z)*exp(y(-1))^a; z=rho*z(-1)+e; q=0.5*q(+1)+exp(z)-1; end;
steady_state_model; z=0; y=0; q=0; end;
shocks; var e; stderr 0.15; var y; stderr 0.02; end;
varobs y;
estimated_params; rho, 0.8, beta_pdf, 0.7, 0.1; stderr e, 0.15, inv_gamma_pdf, 0.15, 0.03; end;
stoch_simul(order=1,periods=140,irf=0,noprint,nograph);
datatomfile('sd',{'y'});
estimation(order=3,pruning,datafile=sd,nobs=30,number_of_particles=100,mode_compute=0,cova_compute=0,mcmc_jumping_covariance=prior_variance,mh_replic=30,mh_nblocks=1,mh_jscale=0.2,mh_drop=0.2,sub_draws=12,moments_varendo,ar=2,bayesian_irf,irf=5,plot_priors=0,nograph,nodisplay,nodiagnostic) y q;
