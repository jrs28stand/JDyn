var p x i u; varexo e;
options_.nograph=true;
 parameters bet kap vt rho; bet=0.99; rho=0.5;
model(linear); p=bet*p(+1)+kap*x+u; x=x(+1)-(i-p(+1)); u=rho*u(-1)+e; end;
steady_state_model; kap=0.1; vt=0.05; p=0; x=0; i=0; u=0; end;
shocks; var e; stderr 1; end;
planner_objective p^2+vt*x^2;
discretionary_policy(instruments=(i),irf=4,planner_discount=0.99,noprint) x p;
