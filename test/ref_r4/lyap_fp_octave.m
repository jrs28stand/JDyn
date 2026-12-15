addpath /root/ref/dynare-7.2/matlab/matrix_solver
more off
% deterministic test matrices (no rand): a = 0.9 * stable via sin/cos pattern
n = 5;
[I,J] = meshgrid(1:n,1:n);
a1 = 0.55*sin(I.*J+0.3*I)./ (1 + abs(I-J));
a1 = a1 / (1.05*max(abs(eig(a1))));       % spectral radius 0.95: slow convergence
b1 = (cos(I+2*J)+1.5*eye(n)); b1 = b1*b1'/10;
a2 = a1*0.98;                              % second call, warm start
b2 = b1*1.1;
a3 = a1/max(abs(eig(a1)))*0.99999;         % third: needs more than 300 iterations from the warm start
b3 = b1;
a4 = a1*0.5; b4 = b1;                      % after fallback: Schur method
x1 = lyapunov_symm(a1,b1,1e-10,1-1e-6,1e-15,3,0);
x2 = lyapunov_symm(a2,b2,1e-10,1-1e-6,1e-15,3,0);
x3 = lyapunov_symm(a3,b3,1e-10,1-1e-6,1e-15,3,0);
x4 = lyapunov_symm(a4,b4,1e-10,1-1e-6,1e-15,3,0);
fid = fopen('out.txt','w');
for x = {x1,x2,x3,x4}
  fprintf(fid,'%.17g ',x{1}(:)); fprintf(fid,'\n');
end
fclose(fid);
fid = fopen('mats.txt','w');
for x = {a1,b1,a2,b2,a3,b3,a4,b4}
  fprintf(fid,'%.17g ',x{1}(:)); fprintf(fid,'\n');
end
fclose(fid);
