@#include "base.inc"
varobs yo p;
@#include "ep.inc"
parameters g1; g1=0.01;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
observation_trends; yo (g1); end;
filter_initial_state; a(0)=0.4; end;
heteroskedastic_shocks; var ea; periods 5:10; values 3; end;
