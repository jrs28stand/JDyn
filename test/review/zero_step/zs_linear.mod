var y z; varexo e;
model(linear);
y = 0.5*y(-1) + 0.2*y(+1) + e;
z = 0.9*z(-1) + y;
end;
shocks; var e; periods 1; values 1e-9; end;
perfect_foresight_setup(periods=20);
perfect_foresight_solver;
