external_function(name=fe1,nargs=2);
var y c z; varexo e; parameters r; r=0.8;
model; z=r*z(-1)+e; c=0.5*c(-1)+0.01*fe1(1+z,1+c(-1))+0.1*c(+1); y=c+z; end;
initval; z=0; c=0.05; y=0.05; e=0; end; steady;
shocks; var e; stderr 0.05; end;
stoch_simul(order=2,irf=0,noprint,nograph) y;
oo_.x=oo_.dr.ghx; oo_.y=oo_.dr.ghxx;
