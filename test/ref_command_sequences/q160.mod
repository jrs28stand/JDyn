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
sp=options_.particle;
// PROBE 1
calib_smoother(datafile='sd3.csv',filtered_vars,filter_step_ahead=[1 2]) k;
// PROBE 2
fn='ar'; options_.(fn)=4;
options_.order=2;
options_.zy.a=7;
// PROBE 3
stoch_simul(noprint,nograph) y;
// PROBE 4
options_.zy.a=7;
// PROBE 5
calib_smoother(datafile='sd3.csv',filtered_vars,filter_step_ahead=[1 2]) k;
// PROBE 6
options_.simul.maxit=50;
options_.nobs=NaN;
options_.order=1;
// PROBE 7
check;
// PROBE 8
options_.particle.number_of_particles=5000;
if exist('oth'); options_=oth; end;
if isfield(options_.occbin,'zz'); options_.occbin=rmfield(options_.occbin,'zz'); end;
// PROBE 9
steady;
// PROBE 10
options_.particle.pruning=false;
sp=options_.particle;
// PROBE 11
stoch_simul(noprint,nograph) y;
// PROBE 12
options_.first_obs=1;
options_.first_obs=1;
options_.mh_replic=2000;
options_.nobs=NaN; options_.first_obs=1;
// PROBE 13
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph) y k;
// PROBE 14
options_.particle.number_of_particles=5000;
// PROBE 15
realtime_shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph,presample=50) y;
// PROBE 16
options_.irf=40;
// PROBE 17
