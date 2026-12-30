var c k z y g; varexo e u; predetermined_variables k;
parameters alp bet del rho gs phi; alp=0.33; bet=0.99; del=0.05; rho=0.8; gs=0.2; phi=1.5;
model; 1/c=bet/c(+1)*(alp*exp(z(+1))*k(+1)^(alp-1)+1-del); c+k(+1)+g=y+(1-del)*k; y=exp(z)*k^alp; z=rho*z(-1)+e; g=gs+0.7*(g(-1)-gs)+u; end;
initval; k=7; y=1.9; c=1.3; g=0.2; z=0; end;
steady;
shocks; var e; stderr 0.02; var u; stderr 0.01; end;
varobs y g;
options_.nograph=true;
estimated_params; rho,0.75,beta_pdf,0.7,0.1; end;
osr_params gs; optim_weights; y 1; c 0.5; end;
if exist('base'); options_=base; end;
options_.particle.zz=1;
// PROBE 1
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0,smoother,nobs=30) y;
// PROBE 2
options_.nobs=NaN;
options_.mh_replic=0;
if exist('base'); options_=base; end;
// PROBE 3
calib_smoother(datafile='sd3.csv',filter_covariance,first_obs=2) k;
// PROBE 4
options_.particle.number_of_particles=5000;
sp=options_.particle;
// PROBE 5
steady;
// PROBE 6
options_.order=2;
// PROBE 7
stoch_simul(order=1,irf=2,noprint,nograph,hp_filter=1600,ar=2) y;
// PROBE 8
options_.dr_cycle_reduction=false;
options_.ar=3;
options_.occbin.simul.zz=2; options_.occbin.simul.periods=33;
// PROBE 9
forecast(periods=4,nograph) y;
// PROBE 10
options_.particle.zz=1;
options_.particle.number_of_particles=300; options_.particle.pruning=true;
options_.hp_filter=0;
options_.zy.a.b=2;
// PROBE 11
osr(irf=0,opt_algo=4,maxit=5,nograph,noprint) y c;
// PROBE 12
options_.occbin.simul.zz=2; options_.occbin.simul.periods=33;
// PROBE 13
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0,order=1,first_obs=4) y;
// PROBE 14
options_.mh_replic=2000;
// PROBE 15
