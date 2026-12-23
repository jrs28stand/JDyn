var y c k z; varexo e u; parameters al be de rh; al=0.33; be=0.97; de=0.05; rh=0.8;
model; y = exp(z)*k(-1)^al; k = y - c + (1-de)*k(-1); 1/c = be/c(+1)*(al*y(+1)/k+1-de); z = rh*z(-1) + e + 0.5*u(-1); end;
initval; e=0; k=8; y=2; c=1.6; z=0; end;
steady; shocks; var e; stderr 0.05; var u; stderr 0.02; corr e,u=0.3; end;
check;
stoch_simul(order=1,irf=0,nomoments,noprint);
extended_path(periods=6,solver_periods=20,use_first_order_solution);
