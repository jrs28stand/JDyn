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
options_.irf=3;
options_.irf=3;
// PROBE 1
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph,first_obs=3) y;
// PROBE 2
options_.particle.number_of_particles=300; options_.particle.pruning=true;
if exist('oth'); options_=oth; end;
options_.order=2;
// PROBE 3
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph,first_obs=3) y;
// PROBE 4
if exist('base'); options_=base; end;
if exist('oth'); options_=oth; end;
options_.particle.number_of_particles=300;
// PROBE 5
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0,order=1,first_obs=4) y;
// PROBE 6
options_.dr_cycle_reduction=false;
options_.dr_cycle_reduction=false;
options_.parameter_set='calibration';
// PROBE 7
stoch_simul(noprint,nograph) y;
// PROBE 8
options_.zz=5;
options_.occbin.simul.zz=2; options_.occbin.simul.periods=33;
// PROBE 9
forecast(periods=4,nograph) y;
// PROBE 10
options_.mh_replic=2000;
base=options_;
// PROBE 11
check;
// PROBE 12
// PROBE 13
