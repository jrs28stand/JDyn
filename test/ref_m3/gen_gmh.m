% Octave 8.4 + Dynare 7.2: gmhmaxlik.m on a small non-Gaussian objective, Octave's streams seeded with rand('state',s); randn('state',s)
function gen_gmh()
  addpath('/root/ref/dynare-7.2/matlab'); addpath('/root/ref/dynare-7.2/matlab/optimization'); addpath('/root/ref/stubs');
  addpath('/root/ref/dynare-7.2/matlab/utilities/general'); addpath('/root/ref/dynare-7.2/matlab/utilities/doc');
  warning('off','all');
  fid = fopen('gmh.txt','w');
  A = [2.0 0.3 0.1; 0.3 1.5 0.2; 0.1 0.2 1.0]; mu = [0.4; -0.2; 0.7];
  fun = @(x) gmh_obj(x, A, mu);
  bounds = [-3 -3 -3; 3 3 3]'; bounds(2,2) = 1.0;
  xinit = [0.0; 0.0; 0.0];
  opt.iterations = 2; opt.number = 400; opt.nclimb = 500; opt.nscale = 1200; opt.target = 1/3; opt.silent = true; opt.console_mode = false;
  cases = {{[], [0.5;Inf;0.2], ''}, {inv(A), [0.5;0.3;0.2], ''}, {[], [0.5;0.3;0.2], "'InitialCovarianceMatrix','identity','AcceptanceRateTarget',0.25"}};
  for k = 1:numel(cases)
    rand('state', 7+k); randn('state', 7+k);
    [pm, hm, sc, mv, fc] = gmhmaxlik(fun, xinit, cases{k}{1}, 0.8, bounds, cases{k}{2}, opt, cases{k}{3});
    v = [pm(:); hm(:); sc; mv; fc];
    fprintf(fid, 'CASE %d %d\n', k, numel(v));
    fprintf(fid, '%s ', dec2hex(typecast(v(:)','uint64'),16).'); fprintf(fid, '\n');
  end
  fclose(fid);
end

function f = gmh_obj(x, A, mu)
  d = x - mu; q = 0;
  for i = 1:3
    for j = 1:3
      q = q + d(i)*A(i,j)*d(j);
    end
  end
  d2 = d.*d;
  f = 0.5*q + 0.05*((d2(1)*d2(1) + d2(2)*d2(2)) + d2(3)*d2(3));
end
