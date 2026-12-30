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
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph,first_obs=2,nobs=40) y;
// PROBE 2
options_.lik_init=1;
// PROBE 3
stoch_simul(noprint,nograph) y;
// PROBE 4
options_.shock_decomp.init_state=1;
options_.zy.a=7;
if exist('oth'); options_=oth; end;
// PROBE 5
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0,order=1,first_obs=4) y;
// PROBE 6
options_.zz=5;
if exist('base'); options_=base; end;
if isfield(options_.particle,'zz'); options_.particle=rmfield(options_.particle,'zz'); end;
options_.ar=3;
// PROBE 7
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0,smoother,nobs=30) y;
// PROBE 8
options_.zy.a.b=2;
// PROBE 9
stoch_simul(order=1,irf=0,noprint,nograph) c y;
// PROBE 10
options_.shock_decomp.init_state=1;
options_.nomoments=false;
if exist('base'); options_=base; end;
// PROBE 11
calib_smoother(datafile='sd3.csv') y;
// PROBE 12
// PROBE 13
