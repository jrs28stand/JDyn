var y z q; varexo e; parameters rho a; rho=0.8; a=0.3;
model; exp(y)=exp(z)*exp(y(-1))^a; z=rho*z(-1)+e; q=0.5*q(+1)+exp(z)-1; end;
steady_state_model; z=0; y=0; q=0; end;
shocks; var e; stderr 0.05; var y; stderr 0.02; end;
varobs y;
estimated_params; rho, 0.8, beta_pdf, 0.7, 0.1; stderr e, 0.05, inv_gamma_pdf, 0.05, inf; end;
stoch_simul(order=1,periods=140,irf=0,noprint,nograph);
datatomfile('sd',{'y'});
options_.debug=true;

estimation(order=2,datafile=sd,first_obs=1,nobs=40,number_of_particles=200,mode_compute=0,cova_compute=0,mh_replic=0,plot_priors=0,nograph,nodisplay);
