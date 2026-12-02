@#ifndef LIKINIT
@#define LIKINIT = 1
@#endif
@#include "fs2000.common.inc"
@#ifdef FIS
filter_initial_state;
m(0) = 1.05;
k(0) = 7.5;
end;
@#endif
@#if LIKINIT == 2
estimation(mode_compute=0, order=1, datafile=fsdat_simul, nobs=192, mh_replic=0, nograph, nodisplay, lik_init=2);
@#else
estimation(mode_compute=0, order=1, datafile=fsdat_simul, nobs=192, mh_replic=0, nograph, nodisplay);
@#endif
