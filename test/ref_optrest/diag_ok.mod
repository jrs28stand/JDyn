var y x;
varexo e;
model;
y = 0.5*y(-1) + 0.2*x(+1) + e;
x = 0.3*x(-1) + 0.1*y;
end;
initval; y = 0; x = 0; end;
shocks; var e; stderr 1; end;
model_diagnostics;
