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
fn='ar'; options_.(fn)=4;
base=options_;
options_.dr_cycle_reduction=false;
// PROBE 1
steady;
// PROBE 2
options_.occbin.simul.zz=2; options_.occbin.simul.periods=33;
options_.periods=0;
// PROBE 3
stoch_simul(order=1,irf=2,noprint,nograph,hp_filter=1600,ar=2) y;
// PROBE 4
options_.dr_cycle_reduction=false;
options_.mh_replic=0;
options_.simul.maxit=50;
options_.hp_filter=0;
// PROBE 5
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0) y;
// PROBE 6
options_.irf=40;
// PROBE 7
shock_decomposition(datafile='sd3.csv',parameter_set=calibration,nograph) y k;
// PROBE 8
// PROBE 9
stoch_simul(order=2,irf=4,noprint,nograph,nomoments) c;
// PROBE 10
options_.hp_filter=0;
// PROBE 11
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0) y;
// PROBE 12
options_.zz=5;
// PROBE 13
steady;
// PROBE 14
options_.particle.zz=1;
options_.zy.a.b=2;
options_.ar=3;
// PROBE 15
estimation(datafile='sd3.csv',mode_compute=0,mh_replic=0,nograph,cova_compute=0,order=1,first_obs=4) y;
// PROBE 16
// PROBE 17
