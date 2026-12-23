var y c k z; varexo e u; parameters al be de rh; al=0.33; be=0.97; de=0.05; rh=0.8;
model; y = exp(z-1)*k(-1)^al; k = y - c + (1-de)*k(-1); 1/c = be/c(+1)*(al*y(+1)/k+1-de); z = 1 + rh*(z(-1)-1) + e + 0.5*u(-1); end;
initval; k=8; y=2; c=1.6; z=1; end; steady; shocks; var e; stderr 0.05; var u; stderr 0.02; end;
stoch_simul(order=1,loglinear,irf=0,nomoments,noprint);
options_.loglinear=false;
steady;
oo_.s2=oo_.steady_state; oo_.f2=options_.logged_steady_state;
stoch_simul(order=1,irf=0,nomoments,noprint);
oo_.s3=oo_.steady_state;
