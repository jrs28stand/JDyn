var x p i u; varexo e; parameters be ka si la; be=0.99; ka=0.1; si=1; la=0.25;
model(linear); x = x(+1) - si*(i-p(+1)); p = be*p(+1)+ka*x+u; u = 0.7*u(-1)+e; end;
shocks; var e; stderr 1; end;
planner_objective p^2+la*x^2;
discretionary_policy(instruments=(i),planner_discount=0.99,discretionary_tol=1e-9,order=1,irf=0,hp_filter=1600,noprint);
evaluate_planner_objective;
