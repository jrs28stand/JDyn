% Octave 8.4 + Dynare 7.2 references of test/test_complex.jl: resol's info(1:2) (evaluate_steady_state, then stochastic_solvers) at the
% parameter vectors below. Run from a scratch copy of this folder: octave --no-gui --eval make_ref
addpath /root/ref/dynare-7.2/matlab; addpath /root/ref/stubs;
cases1 = [2 0.5 0.5 0 1; 0.5 0.5 0.5 0 1; 1-1e-8 0.5 0.5 0 1; 2 0.5 0.5 1 1; 0.5 0.5 0.5 1 1; 2 0.5 0.5 0 0; 1 0.5 0.5 0 1; 0.3 0.7 0.5 0 1];
cases2 = [2 0.5 0.5 0; 0.5 0.5 0.5 0; 3 NaN 0.5 0];
dynare cplx1 noclearall nolog
oo_.dr = set_state_space(oo_.dr, M_); options_.order = 1;
info1 = zeros(rows(cases1), 2);
for k = 1:rows(cases1)
  M_.params = cases1(k,:)';
  [~, info] = resol(0, M_, options_, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state);
  iv = [info(:)' 0 0]; info1(k,:) = iv(1:2);
end
c1 = cases1;
dynare cplx2 noclearall nolog
oo_.dr = set_state_space(oo_.dr, M_); options_.order = 1;
info2 = zeros(rows(cases2), 2);
for k = 1:rows(cases2)
  M_.params = cases2(k,:)';
  [~, info] = resol(0, M_, options_, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state);
  iv = [info(:)' 0 0]; info2(k,:) = iv(1:2);
end
cases1 = c1;
save('-v7', 'octave_info.mat', 'cases1', 'info1', 'cases2', 'info2');
disp(info1); disp(info2);
