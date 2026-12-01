% Octave 8.4 references for test/test_optimizers_exact.jl: cholupdate (the "+" and "-" updates fminunc uses), the symmetric
% eigenproblem (eig: dsyev of the system's reference LAPACK, which cmaes.m uses) and fminunc on the Rosenbrock function with every
% function call recorded.   usage: octave --no-gui r_exact_linalg.m   (writes exact_linalg.mat)
1;
function f = rosen(x)
  global CALLS; CALLS(end+1, :) = x(:)';
  n = length(x); f = sumsq(1 - x(1:n-1)) + 100*sumsq(x(2:n) - x(1:n-1).^2);
end
rand('twister', 1); randn('state', 1);
chol_cases = cell(1, 120);
for k = 1:120
  n = 2 + mod(k, 6);
  A = randn(n, n); R = chol(A'*A + 0.5*eye(n));
  u = 0.7*randn(n, 1);
  v = 0.3*u / max(1, norm(u));
  Ru = cholupdate(R, u, "+");
  [Rd, info] = cholupdate(R, v, "-");
  chol_cases{k} = struct('R', R, 'u', u, 'v', v, 'Ru', Ru, 'Rd', Rd, 'info', info);
end
eig_cases = cell(1, 48);
sizes = [2 3 5 8 11 11 16 25 32];
for k = 1:48
  n = sizes(1 + mod(k, numel(sizes)));
  A = randn(n, n); C = A*A' + 0.1*eye(n); C = triu(C) + triu(C, 1)';
  [B, tmp] = eig(C);
  eig_cases{k} = struct('C', C, 'B', B, 'd', diag(tmp));
end
global CALLS; CALLS = zeros(0, 4);
[x, fv, info, o] = fminunc(@rosen, [-1.2; 1; 0.5; 2], optimset('TolFun', 1e-8, 'TolX', 1e-6, 'MaxFunEvals', 100000));
rb = struct('x', x, 'fval', fv, 'info', info, 'iterations', o.iterations, 'successful', o.successful, 'funcCount', o.funcCount, 'calls', CALLS);
save('-v7', 'exact_linalg.mat', 'chol_cases', 'eig_cases', 'rb');
