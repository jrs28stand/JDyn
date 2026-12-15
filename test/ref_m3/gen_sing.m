% Octave 8.4: sparse A\b for singular square matrices (dmsolve path); hex bits of x
function gen_sing()
  warning('off','all');
  fid = fopen('sing.txt','w');
  rand('twister', 5);
  cases = {};
  % 1: numerically singular (duplicated row), consistent right-hand side
  A = sparse([4 1 0 0 0; 1 3 1 0 0; 0 1 2 1 0; 1 3 1 0 0; 0 0 1 1 5]);
  b = [1;2;3;2;5];
  cases{end+1} = {A,b};
  % 2: structurally singular (a zero column), inconsistent
  A = sparse([2 0 1 0; 0 0 3 1; 1 0 1 0; 0 0 0 2]);
  b = [1;2;3;4];
  cases{end+1} = {A,b};
  % 3: larger, sparse, a zero row and a duplicated column
  n = 12; A = sprandn(n,n,0.3) + speye(n)*3; A(7,:) = 0; A(:,4) = A(:,3);
  b = randn(n,1);
  cases{end+1} = {A,b};
  % 4: rank-deficient block structure
  n = 9; A = sparse(n,n);
  A(1:3,1:3) = [1 2 3;2 4 6;1 0 1]; A(4:6,4:6) = [2 1 0;1 2 1;0 1 2]; A(7:9,7:9) = [1 1 0;1 1 0;0 0 1];
  A(2,5) = 1; A(8,1) = 2;
  b = (1:n)';
  cases{end+1} = {A,b};
  for k = 1:numel(cases)
    A = cases{k}{1}; b = cases{k}{2}; n = size(A,1);
    x = A\b;
    [i,j,v] = find(A);
    fprintf(fid, 'CASE %d %d %d\n', k, n, numel(v));
    fprintf(fid, '%d ', i); fprintf(fid, '\n');
    fprintf(fid, '%d ', j); fprintf(fid, '\n');
    fprintf(fid, '%s ', dec2hex(typecast(v(:)','uint64'),16).'); fprintf(fid, '\n');
    fprintf(fid, '%s ', dec2hex(typecast(b(:)','uint64'),16).'); fprintf(fid, '\n');
    fprintf(fid, '%s ', dec2hex(typecast(x(:)','uint64'),16).'); fprintf(fid, '\n');
  end
  fclose(fid);
end
