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
options_.nobs=NaN; options_.first_obs=1;
// PROBE 1
stoch_simul(irf=0,noprint,nograph,periods=50);
// PROBE 2
fn='ar'; options_.(fn)=4;
options_.particle.zy.c(3)=4;
// PROBE 3
stoch_simul(order=1,irf=0,noprint,nograph) c y;
// PROBE 4
if isfield(options_,'zz'); options_=rmfield(options_,'zz'); end;
if isfield(options_,'simul'); s=options_.simul; s.maxit=33; options_.simul=s; end;
options_.order=2;
// PROBE 5
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0,smoother,nobs=30) y;
// PROBE 6
options_.nobs=NaN;
if isfield(options_.occbin,'zz'); options_.occbin=rmfield(options_.occbin,'zz'); end;
// PROBE 7
stoch_simul(noprint,nograph) y;
// PROBE 8
options_.ar=3;
options_.order=2;
// PROBE 9
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph,first_obs=3) y;
// PROBE 10
options_.loglinear=false;
options_.ar=5;
options_.first_obs=1;
options_.parameter_set='calibration';
// PROBE 11
calib_smoother(datafile='sd3.csv',filter_covariance,first_obs=2) k;
// PROBE 12
options_.shock_decomp.init_state=1;
// PROBE 13
check;
// PROBE 14
// PROBE 15
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph,first_obs=2,nobs=40) y;
// PROBE 16
// PROBE 17
