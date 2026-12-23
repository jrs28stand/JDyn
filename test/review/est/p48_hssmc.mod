@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=0,posterior_sampling_method='hssmc',posterior_sampler_options=('steps',5,'lambda',2,'particles',200,'scale',0.5),nodiagnostic,nograph) yo;
