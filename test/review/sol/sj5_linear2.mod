var y k; varexo e; parameters r s; r=0.5; s=0.9;
model(linear); y=r*y(-1)+e; k=0.3*y+0.2*k(-1); end;
shocks; var e; stderr 1; end;
planner_objective(y^2+k^2); ramsey_model(planner_discount=0.99,instruments=(k));
stoch_simul(order=2,irf=2,nograph) y;
oo_.zz=options_.order;
evaluate_planner_objective;
stoch_simul(order=1,irf=2,nograph) y;
oo_.z2=options_.order;
