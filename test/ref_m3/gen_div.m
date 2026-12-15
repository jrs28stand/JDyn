% Octave 8.4 A\B and A/B on dense matrices (all the dispatch routes); run: octave gen_div.m
rand("twister", 3); randn("twister", 3);
fid = fopen('div.txt','w');
function wm(fid, tag, M)
  fprintf(fid, '%s %d %d\n', tag, rows(M), columns(M));
  fprintf(fid, '%.17g ', M(:)); fprintf(fid, '\n');
end
cases = {};
n = 6;
G = randn(n); S = G*G' + eye(n); L = tril(G) + 3*eye(n); U = triu(G) + 3*eye(n);
cases = {G, S, L, U, randn(7,3), randn(3,7), [1 2 3;4 5 6;7 8 9], [1 2;2 4], zeros(3), [1 2;0 1e-20], [1 0 0;0 1e-20 0;0 0 1], ...
         [1 1;1 1+1e-16], [4 2;2 1+1e-17], [1 2 3;4 5 6;7 8 9]+0, G(:,1:4)*G(1:4,:), [2 1;1 2], [1e-30 0;0 1e-30], [1 1e-17;0 1e-17], S(1:4,1:4)*1e-20+diag([1 1 1 1e-30]) };
k = 0;
for c = 1:numel(cases)
  A = cases{c}; B = randn(rows(A), 2);
  wm(fid, 'A', A); wm(fid, 'B', B); wm(fid, 'X', A\B);
  C = randn(2, columns(A));            % C / A  needs columns(C) == columns(A)
  wm(fid, 'C', C); wm(fid, 'Y', C/A);
end
fclose(fid);
