% Octave 8.4 + Dynare 7.2 references of test/test_m1.jl ("stack_solve_algo=7 with controlled paths"): solve_stacked_problem.m's
% controlled-paths branch (controlled_paths_wrapper) with each solve_algo below. Run from a scratch copy of this folder:
%   octave --no-gui --eval make_ref
addpath /root/ref/dynare-7.2/matlab; addpath /root/ref/stubs;
algos = [0 1 2 3 4 9];
src = fileread('cp7.mod');
ref = struct();
for a = algos
  name = sprintf('cp7_%d', a);
  fid = fopen([name '.mod'], 'w'); fprintf(fid, '%s', strrep(src, 'SOLVE_ALGO', int2str(a))); fclose(fid);
  try
    eval(['dynare ' name ' noclearall nolog']);
    ref.(name) = struct('status', double(oo_.deterministic_simulation.status), 'endo_simul', oo_.endo_simul, 'exo_simul', oo_.exo_simul);
  catch err
    ref.(name) = struct('status', -1, 'message', err.message);
  end
end
% linear_approximation with stack_solve_algo=7 and controlled paths: Dynare's error
fid = fopen('cp7_lin.mod', 'w'); fprintf(fid, '%s', strrep(strrep(src, 'SOLVE_ALGO', '4'), 'stack_solve_algo=7', 'stack_solve_algo=7, linear_approximation')); fclose(fid);
try
  dynare cp7_lin noclearall nolog
  ref.cp7_lin = struct('status', double(oo_.deterministic_simulation.status), 'message', '');
catch err
  ref.cp7_lin = struct('status', -1, 'message', err.message, 'results_mat', double(exist('cp7_lin/Output/cp7_lin_results.mat', 'file') == 2));
end
save('-mat7-binary', 'octave_cp7.mat', '-struct', 'ref');
