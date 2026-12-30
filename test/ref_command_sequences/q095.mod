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
options_.particle.pruning=false;
// PROBE 1
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph) y k;
// PROBE 2
options_.simul.maxit=50;
// PROBE 3
calib_smoother(datafile='sd3.csv',filtered_vars,filter_step_ahead=[1 2]) k;
// PROBE 4
options_.nobs=NaN; options_.first_obs=1;
if exist('sp'); options_.particle=sp; end;
if isfield(options_.particle,'zz'); options_.particle=rmfield(options_.particle,'zz'); end;
// PROBE 5
calib_smoother(datafile='sd3.csv') y;
// PROBE 6
options_.particle.pruning=false;
options_.parameter_set='calibration';
// PROBE 7
osr(irf=0,opt_algo=4,maxit=5,nograph,noprint) y c;
// PROBE 8
options_.particle.zy.c(3)=4;
options_.nomoments=false;
if isfield(options_,'simul'); s=options_.simul; s.maxit=33; options_.simul=s; end;
if isfield(options_,'simul'); s=options_.simul; s.maxit=33; options_.simul=s; end;
// PROBE 9
calib_smoother(datafile='sd3.csv',filter_covariance,first_obs=2) k;
// PROBE 10
options_.shock_decomp.init_state=1;
// PROBE 11
stoch_simul(irf=0,noprint,nograph,periods=50);
// PROBE 12
// PROBE 13
