@#include "base.inc"
varobs yo p;
parameters g1 g2; g1=0.01; g2=0.02;
observation_trends; yo (g1); end;
observation_trends; p (g2); end;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
