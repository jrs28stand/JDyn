// Complex values at Dynare's checkpoints (test/test_complex.jl): a parameter computed by the steady_state_model block
var y;
varexo e;
parameters a b rho g;
a = 2; b = 0.5; rho = 0.5; g = 0;
model;
y = rho*y(-1) + (1-rho)*g + e;
end;
steady_state_model;
g = (a - 1)^b;
y = g;
end;
shocks;
var e; stderr 0.01;
end;
steady;
check;
