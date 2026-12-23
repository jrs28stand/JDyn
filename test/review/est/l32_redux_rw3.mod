@#include "base_rw.inc"
varobs yo p;
calib_smoother(datafile=d,smoother_redux,diffuse_filter,filtered_vars,filter_step_ahead=[1,3],filter_covariance,smoothed_state_uncertainty) yo p;
