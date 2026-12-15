pkg load optim
rand('twister', 99); randn('state', 5);
fid = fopen('glpk_patterns.txt','w');
nbad = 0; ntot = 0; nbadkinds = containers.Map();
for k=1:400
  n = 1 + floor(rand()*7);
  lo = -Inf(n,1); hi = Inf(n,1);
  for j=1:n
    u = rand();
    kind = floor(rand()*4);   % 0 none,1 lo only,2 hi only,3 both
    switch kind
      case 1, lo(j) = randn()*2;
      case 2, hi(j) = randn()*2;
      case 3, lo(j) = randn()*2; hi(j) = lo(j) + rand()*3; 
    end
    if rand()<0.1 && isfinite(lo(j)), lo(j)=0; end
    if rand()<0.1 && isfinite(hi(j)), hi(j)=0; end
  end
  E = eye(n); lidx = lo != -Inf; uidx = hi != Inf;
  Ain = [E(lidx,:); -E(uidx,:)]; bin = [lo(lidx); -hi(uidx)];
  n_in = numel(bin);
  if n_in == 0, continue; end
  gamma = eye(n_in); Atmp=[Ain, gamma]; btmp=bin; ctmp=[zeros(n,1); ones(n_in,1)]; lbg=[-Inf(n,1); zeros(n_in,1)];
  [P, FMIN, status] = glpk(ctmp, Atmp, btmp, lbg, [], repmat('L', n_in, 1));
  pred = zeros(n,1);
  for j=1:n
    if isfinite(lo(j)) && isfinite(hi(j)), pred(j) = min(max(0,lo(j)),hi(j));
    elseif isfinite(lo(j)), pred(j) = lo(j);
    elseif isfinite(hi(j)), pred(j) = hi(j);
    else pred(j) = 0; end
  end
  if any(isfinite(lo) & isfinite(hi) & (lo > hi)), continue; end
  ntot++;
  fprintf(fid, '%d\n', n);
  fprintf(fid, '%s ', num2hex(lo)'); fprintf(fid, '\n'); fprintf(fid, '%s ', num2hex(hi)'); fprintf(fid, '\n'); fprintf(fid, '%s ', num2hex(P(1:n))'); fprintf(fid, '\n');
  if false
    nbad++;
    if nbad <= 12
      printf('status %d FMIN %g\n lo %s\n hi %s\n P %s\n pred %s\n', status, FMIN, mat2str(lo',4), mat2str(hi',4), mat2str(P(1:n)',4), mat2str(pred',4));
    end
  end
end
printf('total %d bad %d\n', ntot, nbad);
