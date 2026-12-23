var y; varexo e; parameters r s;
load load_text.txt;
r = load_text(1); s = load_text(2);
load two-rows.dat;
oo_.m = two_rows; mm = load('two-rows.dat'); oo_.m2 = mm(2,:); oo_.s = size(load_text);
model; y = r*y(-1) + s + e; end;
initval; y=0; end; steady;
shocks; var e; periods 1; values 0.1; end;
perfect_foresight_setup(periods=10); perfect_foresight_solver;
