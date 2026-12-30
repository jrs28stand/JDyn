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
options_.loglinear=false;
options_.irf=40;
if exist('sp'); options_.particle=sp; end;
// PROBE 1
stoch_simul(noprint,nograph) y;
// PROBE 2
// PROBE 3
stoch_simul(noprint,nograph) y;
// PROBE 4
options_.particle.number_of_particles=300; options_.particle.pruning=true;
options_.mh_replic=0;
// PROBE 5
stoch_simul(order=1,irf=0,noprint,nograph) c y;
// PROBE 6
options_.occbin.simul.zz=2; options_.occbin.simul.periods=33;
if isfield(options_,'simul'); s=options_.simul; s.maxit=33; options_.simul=s; end;
options_.occbin.zz=1;
base=options_;
// PROBE 7
stoch_simul(order=1,irf=0,noprint,nograph) c y;
// PROBE 8
options_.zy.a.b=2;
// PROBE 9
stoch_simul(order=2,irf=4,noprint,nograph,nomoments) c;
// PROBE 10
options_.zz=5;
if isfield(options_.occbin,'zz'); options_.occbin=rmfield(options_.occbin,'zz'); end;
// PROBE 11
calib_smoother(datafile='sd3.csv',filtered_vars,filter_step_ahead=[1 2]) k;
// PROBE 12
options_.irf=40;
options_.lik_init=1;
if isfield(options_,'zz'); options_=rmfield(options_,'zz'); end;
// PROBE 13
stoch_simul(order=1,irf=0,loglinear,noprint,nograph) c;
// PROBE 14
options_.parameter_set='calibration';
options_.order=2;
// PROBE 15
initial_condition_decomposition(nodisplay) y;
// PROBE 16
// PROBE 17
