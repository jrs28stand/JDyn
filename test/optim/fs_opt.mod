@#ifndef MC
@#define MC = 8
@#endif
@#include "fs2000.common.inc"
estimation(mode_compute=@{MC}, silent_optimizer, order=1, datafile=fsdat_simul, nobs=192, mh_replic=0, nograph, nodisplay);
