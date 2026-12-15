pkg load optim  % writes qp_cases.txt in the current folder: 200 random bound-constrained QPs in sqp's form, with Octave's qp results
rand('twister', 12345); randn('state', 777);
fid = fopen('qp_cases.txt','w');
function wmat(fid, name, M)
  fprintf(fid, '%s %d %d\n', name, rows(M), columns(M));
  for i=1:rows(M); for j=1:columns(M); fprintf(fid, '%s ', num2hex(M(i,j))); end; fprintf(fid, '\n'); end
end
ncase = 200;
fprintf(fid, '%d\n', ncase);
for k=1:ncase
  n = 1 + floor(rand()*10);
  Q = randn(n,n); 
  if rand() < 0.5, scal = 10^(randi(6)-3); else scal = 1; end
  B = (Q*Q' + 0.1*eye(n)) * scal;
  % make B resemble a BFGS iterate: not exactly symmetric sometimes
  if rand() < 0.3, B = B + 1e-17*randn(n,n); end
  c = randn(n,1) * 10^(randi(5)-3);
  x = randn(n,1) * 2;
  lb = x - rand(n,1)*3; ub = x + rand(n,1)*3;
  % some bound violations / infinite bounds
  if rand() < 0.3, lb(1) = -Inf; end
  if rand() < 0.3, ub(n) = Inf; end
  if rand() < 0.2, i = 1+floor(rand()*n); lb(i) = x(i) - 1e-9*rand(); end
  if rand() < 0.2, i = 1+floor(rand()*n); ub(i) = x(i) + 1e-3*rand(); end
  if rand() < 0.15, i = 1+floor(rand()*n); lb(i) = x(i) + 0.5; end   % x infeasible for the box
  ub = max(ub, lb);
  lidx = lb != -Inf; uidx = ub != Inf;
  E = eye(n);
  C = [E(lidx,:); -E(uidx,:)];
  ci = [x(lidx) - lb(lidx); ub(uidx) - x(uidx)];
  d = -ci;
  tol = sqrt(eps);
  [p, obj, INFO, lambda] = qp(x, B, c, zeros(0,n), zeros(0,1), [], [], d, C, Inf(size(d)), struct('TolX', tol));
  wmat(fid, 'x', x); wmat(fid, 'B', B); wmat(fid, 'c', c); wmat(fid, 'd', d); wmat(fid, 'C', C);
  wmat(fid, 'p', p); wmat(fid, 'lambda', lambda(:)); fprintf(fid, 'info %d %d\n', INFO.info, INFO.solveiter);
  wmat(fid, 'obj', obj);
end
fclose(fid);
