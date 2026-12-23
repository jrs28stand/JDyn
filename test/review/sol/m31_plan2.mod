var y pai i a; varexo e; parameters bet kap sig rho pstar; bet=0.99; kap=0.1; sig=1; rho=0.8; pstar=0;
model; pai=bet*pai(+1)+kap*y; y=y(+1)-(i-pai(+1))/sig+a; a=rho*a(-1)+e; end;
shocks; var e; stderr 0.01; end;
planner_objective pai^2+0.5*y^2;
ramsey_model(instruments=(i));
stoch_simul(order=1,irf=2,nograph);
evaluate_planner_objective;
stoch_simul(order=2,irf=2,nograph);
evaluate_planner_objective;
