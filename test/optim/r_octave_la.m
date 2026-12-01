% Octave 8.4 references for test/test_octave_la.jl: rcond, det, inv of one matrix variable (as kalman_filter.m uses them) and the
% quadratic form v'*iF*v.   usage: octave --no-gui r_octave_la.m   (writes octave_la.mat)
rand('twister', 7); randn('state', 7);
cases = {};
sizes = [1 2 3 4 5 6 7 8 10 12 16 20 33 50];
for k = 1:300
  n = sizes(1 + mod(k, numel(sizes)));
  kind = mod(k, 6);
  A = randn(n, n);
  switch kind
    case 0, F = A*A' + 0.5*eye(n); F = (F + F')/2;                 % exactly symmetric, positive definite
    case 1, F = A*A' + 0.1*eye(n);                                 % symmetric by construction up to rounding
    case 2, F = A + 3*eye(n);                                      % general
    case 3, F = diag(abs(randn(n,1)) + 0.1);                       % diagonal
    case 4, B = randn(n, max(1,n-1)); F = B*B' + 1e-9*eye(n); F = (F+F')/2;   % nearly singular
    case 5, F = triu(A) + 2*eye(n);                                % triangular
  end
  v = randn(n, 1);
  rc = rcond(F); d = det(F); iF = inv(F);
  q = v'*iF*v;
  cases{end+1} = struct('F', F, 'v', v, 'rcond', rc, 'det', d, 'inv', iF, 'q', q);
end
save('-v7', 'octave_la.mat', 'cases');
