var y  c k z; varexo e; parameters al be de rh; al=0.33; be=0.97; de=0.05; rh=0.8;
model; y = exp(z)*k(-1)^al; k = y - c + (1-de)*k(-1); 1/c = be/c(+1)*(al*y(+1)/k+1-de); z = rh*z(-1) + 0.1*e; end;
initval; e=0; k=8; y=2; c=1.6; z=0; end; steady;
endval; e=0.2; k=8; y=2; c=1.6; z=0.1; end; steady;
shocks; var e; periods 1; values 0.5; end;
perfect_foresight_setup(periods=20);
perfect_foresight_solver(stack_solve_algo=7,linear_approximation);
