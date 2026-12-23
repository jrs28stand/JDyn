@#include "base.inc"
varobs yo p;
@#include "ep.inc"
data(file='dx.xlsx',xls_sheet='two',xls_range=A1:B71);
estimation(mode_compute=4,mh_replic=0,nograph) yo p;
