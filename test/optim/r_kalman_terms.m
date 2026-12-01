% Octave 8.4 references for test/test_octave_la.jl: Dynare 7.2's kalman_filter.m on random stable state-space models, with F, v,
% log(det(F)), inv(F) and the period's likk recorded at every period, and the final LIK / likk.   usage: octave --no-gui r_kalman_terms.m
addpath('/root/ref/dynare-7.2/matlab'); addpath('/root/ref/stubs');
dynare_config;
rand('twister', 11); randn('state', 11);
src = fileread('/root/ref/dynare-7.2/matlab/kalman/likelihood/kalman_filter.m');
src = strrep(src, 'likk(s) = log_dF+transpose(v)*iF*v;', ['likk(s) = log_dF+transpose(v)*iF*v; global TR; TR{end+1} = {F, v, log_dF, iF, likk(s), rescale_prediction_error_covariance0};']);
src = strrep(src, 'function [LIK, LIKK, a, P] = kalman_filter(', 'function [LIK, LIKK, a, P] = kalman_filter_tr(');
mkdir('shadow'); fid = fopen('shadow/kalman_filter_tr.m', 'w'); fputs(fid, src); fclose(fid); addpath([pwd '/shadow']);
global TR;
models = {};
cfg = [ 1 4 0; 2 5 0; 3 6 0; 5 8 0; 7 12 0; 2 6 1; 3 8 1; 4 9 1; 6 10 0; 8 12 1; 10 16 0; 3 5 2; 4 7 2 ];
for k = 1:rows(cfg)
  pp = cfg(k,1); mm = cfg(k,2); hk = cfg(k,3);
  T = randn(mm); T = 0.9*T/max(abs(eig(T)));
  rr = max(2, min(mm, pp+1)); R = [eye(rr); zeros(mm-rr, rr)]; Q = diag(0.1 + rand(rr,1));
  QQ = R*Q*R'; P = reshape((eye(mm^2) - kron(T,T)) \ QQ(:), mm, mm); P = (P+P')/2;
  z = (1:pp)';
  switch hk
    case 0, H = zeros(pp);
    case 1, H = diag(0.05 + 0.1*rand(pp,1));
    case 2, H = 1e-13*eye(pp);            % F nearly singular (stochastic singularity): rescaling branch
  end
  smpl = 120; Y = randn(pp, smpl) * 0.5;
  TR = {};
  [LIK, LIKK] = kalman_filter_tr(Y, 1, smpl, zeros(mm,1), P, 1e-10, 1e-6, 0, 0, T, Q, R, H, z, mm, pp, rr, 0, 0, [], false, false);
  models{end+1} = struct('Y', Y, 'T', T, 'Q', Q, 'R', R, 'H', H, 'z', z, 'P', P, 'LIK', LIK, 'LIKK', LIKK, 'tr', {TR});
end
save('-v7', 'kalman_terms.mat', 'models');
