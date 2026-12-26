var y; varexo x; parameters a b; a=0.5; b=1;
model; y^3 = a*y(-1)^3 + b*x; end;
initval; y=1; x=0.5; end;
options_.homotopy_values = [4 1 NaN 0.2; 1 1 0.5 3];
options_.homotopy_from_initval_to_endval = false;
steady(homotopy_mode=2, homotopy_steps=5);
fprintf('%.17g\n', oo_.steady_state, M_.params, oo_.exo_steady_state);
