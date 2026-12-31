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
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph) y k;
// PROBE 2
options_.occbin.simul.zz=2; options_.occbin.simul.periods=33;
options_.periods=0;
if isfield(options_,'zz'); options_=rmfield(options_,'zz'); end;
// PROBE 3
stoch_simul(order=2,irf=4,noprint,nograph,nomoments) c;
// PROBE 4
options_.particle.pruning=false;
options_.particle.pruning=false;
options_.zy.a.b=2;
// PROBE 5
stoch_simul(noprint,nograph) y;
// PROBE 6
options_.nomoments=false;
options_.nomoments=false;
options_.periods=0;
options_.shock_decomp.init_state=1;
// PROBE 7
forecast(periods=4,nograph) y;
// PROBE 8
// PROBE 9
calib_smoother(datafile='sd3.csv') y;
// PROBE 10
// PROBE 11
check;
// PROBE 12
options_.particle.pruning=false;
options_.shock_decomp.init_state=1;
options_.loglinear=false;
// PROBE 13
calib_smoother(datafile='sd3.csv',filter_covariance,first_obs=2) k;
// PROBE 14
options_.order=2;
options_.particle.pruning=false;
// PROBE 15
stoch_simul(order=3,irf=0,noprint,nograph,nomoments) y;
// PROBE 16
options_.loglinear=false;
// PROBE 17
