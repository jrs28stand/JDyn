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
// PROBE 1
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph,first_obs=3) y;
// PROBE 2
// PROBE 3
calib_smoother(datafile='sd3.csv',filter_covariance,first_obs=2) k;
// PROBE 4
options_.ar=3;
// PROBE 5
stoch_simul(order=2,irf=4,noprint,nograph,nomoments) c;
// PROBE 6
options_.irf=3;
options_.hp_filter=0;
if isfield(options_.occbin,'zz'); options_.occbin=rmfield(options_.occbin,'zz'); end;
// PROBE 7
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0) y;
// PROBE 8
options_.lik_init=1;
options_.ar=3;
options_.order=2;
options_.loglinear=false;
// PROBE 9
steady;
// PROBE 10
options_.zz=5;
options_.ar=5;
// PROBE 11
identification(order=1,nograph,no_identification_strength);
// PROBE 12
// PROBE 13
