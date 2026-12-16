// Complex values at Dynare's checkpoints (test/test_complex.jl): a fractional power of y, which is negative for a < 1
var y c;
varexo e;
parameters a b rho d19 d22;
a = 2; b = 0.5; rho = 0.5; d19 = 0; d22 = 1;
model;
c = a^b*y^b;
y = rho*y(-1) + (1-rho)*(a - 1) + e;
end;
steady_state_model;
y = a - 1 + 0*log(d22);
c = a^b*y^b + d19;
end;
shocks;
var e; stderr 0.01;
end;
steady;
check;
