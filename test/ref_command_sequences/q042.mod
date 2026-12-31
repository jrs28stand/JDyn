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
options_.hp_filter=0;
// PROBE 1
stoch_simul(order=2,irf=4,noprint,nograph,nomoments) c;
// PROBE 2
if isfield(options_,'simul'); s=options_.simul; s.maxit=33; options_.simul=s; end;
base=options_;
// PROBE 3
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph,first_obs=2,nobs=40) y;
// PROBE 4
if exist('sp'); options_.particle=sp; end;
options_.zz=5;
options_.lik_init=1;
// PROBE 5
identification(order=1,nograph,no_identification_strength);
// PROBE 6
options_.simul.maxit=50;
options_.first_obs=1;
options_.order=1;
options_.particle.number_of_particles=300;
// PROBE 7
calib_smoother(datafile='sd3.csv',filter_covariance,first_obs=2) k;
// PROBE 8
oth=options_; oth.irf=9; oth.particle.number_of_particles=11; oth.newf=1;
options_.occbin.zz=1;
options_.zy.a=7;
options_.zy.a=7;
// PROBE 9
stoch_simul(noprint,nograph) y;
// PROBE 10
if isfield(options_.particle,'zz'); options_.particle=rmfield(options_.particle,'zz'); end;
// PROBE 11
calib_smoother(datafile='sd3.csv') y;
// PROBE 12
// PROBE 13
