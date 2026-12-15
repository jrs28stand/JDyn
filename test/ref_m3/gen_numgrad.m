% Octave 8.4: Dynare 7.2's csminwel1 with NumgradAlgorithm 2, 3, 5, 13, 15 on a 4-parameter objective with a rejected region; run: octave gen_numgrad.m
addpath('/root/ref/dynare-7.2/matlab'); addpath('/root/ref/dynare-7.2/matlab/optimization'); addpath('/root/ref/stubs'); addpath('/root/ref/dynare-7.2/matlab/utilities/general');
global options_ M_ oo_
fid = fopen('numgrad.txt','w');
x0 = [0.3; -0.4; 1.1; 0.7];
function [fval, info, exit_flag, arg1, arg2] = obj(x)
  info = [0 0 0 0]; exit_flag = 1; arg1 = []; arg2 = [];
  if x(3) > 2.5 || x(1) < -2
    info = [1 0 0 7.5]; fval = NaN; exit_flag = 0; return
  end
  fval = 100*(x(2)-x(1)^2)^2 + (1-x(1))^2 + 10*(x(3)-x(2)^2)^2 + (x(4)-0.2)^4 + 0.5*abs(x(3)-1.3)^1.5;
end
for method = [2 3 5 13 15]
  [fh, xh, gh, H, itct, fcount, retcodeh] = csminwel1(@obj, x0, 1e-4*eye(4), [], 1e-7, 60, method, 1e-5, false, false);
  fprintf(fid, 'M %d %.17g %d %d %d\n', method, fh, itct, fcount, retcodeh);
  fprintf(fid, '%.17g ', xh); fprintf(fid, '\n');
  fprintf(fid, '%.17g ', gh); fprintf(fid, '\n');
end
fclose(fid);
