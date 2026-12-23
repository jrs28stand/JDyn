var c k; varexo x; parameters alph delt bet aa; alph=0.5; delt=0.02; bet=0.05; aa=0.5;
model; c + k = aa*x*k(-1)^alph + (1-delt)*k(-1); 1/c = (1/(1+bet))*(aa*alph*x(+1)*k^(alph-1) + 1 - delt)/c(+1); end;
initval; x = 1; k = 12; c = 1.5; end;
steady;
shocks(learnt_in=2); var x; periods 3; values (2*aa+0.2); end;
aa=0.55;
steady;
perfect_foresight_with_expectation_errors_setup(periods=60);
perfect_foresight_with_expectation_errors_solver;
