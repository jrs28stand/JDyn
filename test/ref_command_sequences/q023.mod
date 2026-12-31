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
if exist('sp'); options_.particle=sp; end;
options_.particle.zz=1;
oth=options_; oth.irf=9; oth.particle.number_of_particles=11; oth.newf=1;
// PROBE 1
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph,first_obs=2,nobs=40) y;
// PROBE 2
if exist('base'); options_=base; end;
options_.ar=5;
options_.ar=5;
// PROBE 3
calib_smoother(datafile='sd3.csv',filtered_vars,filter_step_ahead=[1 2]) k;
// PROBE 4
options_.particle.number_of_particles=300;
sp=options_.particle;
options_.particle.number_of_particles=5000;
// PROBE 5
identification(order=1,nograph,no_identification_strength);
// PROBE 6
options_.zy.a.b=2;
// PROBE 7
steady;
// PROBE 8
// PROBE 9
calib_smoother(datafile='sd3.csv') y;
// PROBE 10
sp=options_.particle;
options_.loglinear=false;
if exist('sp'); options_.particle=sp; end;
options_.shock_decomp.init_state=0;
// PROBE 11
steady;
// PROBE 12
options_.particle.pruning=false;
options_.occbin.simul.zz=2; options_.occbin.simul.periods=33;
options_.mh_replic=2000;
options_.periods=0;
// PROBE 13
steady;
// PROBE 14
options_.hp_filter=0;
fn='ar'; options_.(fn)=4;
if exist('base'); options_=base; end;
options_.zy.a.b=2;
// PROBE 15
calib_smoother(datafile='sd3.csv') y;
// PROBE 16
// PROBE 17
