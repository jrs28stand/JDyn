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
options_.order=1;
// PROBE 1
stoch_simul(order=2,irf=4,noprint,nograph,nomoments) c;
// PROBE 2
if isfield(options_.particle,'zz'); options_.particle=rmfield(options_.particle,'zz'); end;
// PROBE 3
stoch_simul(order=3,irf=0,noprint,nograph,nomoments) y;
// PROBE 4
options_.mh_replic=0;
// PROBE 5
stoch_simul(irf=0,noprint,nograph,periods=50);
// PROBE 6
options_.occbin.zz=1;
// PROBE 7
calib_smoother(datafile='sd3.csv') y;
// PROBE 8
if isfield(options_.occbin,'zz'); options_.occbin=rmfield(options_.occbin,'zz'); end;
// PROBE 9
calib_smoother(datafile='sd3.csv',filtered_vars,filter_step_ahead=[1 2]) k;
// PROBE 10
options_.shock_decomp.init_state=0;
options_.irf=3;
// PROBE 11
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0,order=1,first_obs=4) y;
// PROBE 12
// PROBE 13
