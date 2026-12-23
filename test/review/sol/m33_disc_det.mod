var y pie i u; varexo e v; varexo_det g; parameters bet kap sig rho lam; bet=0.99; kap=0.1; sig=1; rho=0.5; lam=0.25;
model(linear); pie=bet*pie(+1)+kap*y+u; y=y(+1)-sig*(i-pie(+1))+v+g; u=rho*u(-1)+e; end;
shocks; var e; stderr 0.1; var v; stderr 0.2; var g; periods 1:2; values 0.1; end;
planner_objective pie^2+lam*y^2;
discretionary_policy(instruments=(i),irf=4,planner_discount=bet,noprint,nograph) y pie i;
