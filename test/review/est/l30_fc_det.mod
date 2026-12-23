var y p r a u yo; varexo ea eu er; varexo_det g; parameters b k s rr fp fy ra ru cy;
b=0.99; k=0.1; s=1; rr=0.7; fp=1.5; fy=0.2; ra=0.8; ru=0.5; cy=0.3;
model;
  y = y(+1) - s*(r-p(+1)) + a + g;
  p = b*p(+1) + k*y + u;
  r = rr*r(-1) + (1-rr)*(fp*p+fy*y) + er;
  a = ra*a(-1) + ea;
  u = ru*u(-1) + eu;
  yo = y + cy;
end;
steady_state_model; y=0; p=0; r=0; a=0; u=0; yo=cy; end;
shocks; var ea; stderr 0.3; var eu; stderr 0.2; var er; stderr 0.25; var g; periods 2:4; values 0.5; end;
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,forecast=8,nograph) yo p r;
