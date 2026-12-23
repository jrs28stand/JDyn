var y z; varexo e; parameters rho; rho=0.5;
model; y = rho*y(-1) + e; z = 0.5*z(+1) + y; end;
steady_state_model; y = 0; z = 0; end;
shocks; var e; stderr 1; end;
check;
