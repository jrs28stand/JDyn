@#include "base.inc"
varobs yo p;
parameters g1 g2; g1=0.01; g2=0.02;
observation_trends; yo (g1); end;
observation_trends; p (g2); end;
calib_smoother(datafile=d) yo p;
