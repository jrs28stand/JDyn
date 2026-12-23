var(log) y; var c k z; varexo e; parameters al be de rh; al=0.33; be=0.97; de=0.05; rh=0.8;
model; y = exp(z)*k(-1)^al; k = y - c + (1-de)*k(-1); 1/c = be/c(+1)*(al*y(+1)/k+1-de); z = rh*z(-1) + 0.1*e; end;
initval; e=0; k=8; y=2; c=1.6; z=0; end;
steady;
histval; k(0)=7; end;
perfect_foresight_setup(periods=40);
perfect_foresight_solver;
