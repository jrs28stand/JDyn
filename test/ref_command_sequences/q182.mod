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
stoch_simul(irf=0,noprint,nograph,periods=50);
// PROBE 2
options_.mh_replic=2000;
options_.occbin.simul.zz=2; options_.occbin.simul.periods=33;
options_.mh_replic=2000;
// PROBE 3
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph) y k;
// PROBE 4
// PROBE 5
realtime_shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph,presample=50) y;
// PROBE 6
options_.particle.pruning=false;
// PROBE 7
initial_condition_decomposition(nodisplay) y;
// PROBE 8
options_.periods=0;
options_.zy.a.b=2;
// PROBE 9
stoch_simul(noprint,nograph) y;
// PROBE 10
if isfield(options_.occbin,'zz'); options_.occbin=rmfield(options_.occbin,'zz'); end;
options_.order=1;
options_.particle.number_of_particles=300; options_.particle.pruning=true;
// PROBE 11
forecast(periods=4,nograph) y;
// PROBE 12
// PROBE 13
