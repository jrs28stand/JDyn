% Octave 8.4 fzero on a set of functions/options: x, fval, info, iterations, funcCount, bracket; run: octave gen_fzero.m
fid = fopen('fzero.txt','w');
fs = {@(x) x.^3 - 2*x - 5, @cos, @(x) exp(x) - 3, @(x) x.^(1/3) - 1e-3, @(x) (x-1).^3, @(x) tanh(x-0.3), @(x) sin(x) + 0.5, @(x) x - 2, @(x) log(x) - 1.2};
x0s = {2, [0 3], 1, [0 1], 0, 5, 0.5, -3, 3, [1 5], 0.0004, 100};
k = 0;
for i = 1:numel(fs)
  for j = 1:numel(x0s)
    for o = 1:3
      switch o
        case 1, opt = struct();
        case 2, opt = optimset('TolX', 1e-9);
        case 3, opt = optimset('TolX', 0, 'MaxIter', 7);
      end
      try
        [x, fv, info, out] = fzero(fs{i}, x0s{j}, opt);
        fprintf(fid, '%d %d %d %.17g %.17g %d %d %d %.17g %.17g %.17g %.17g\n', i, j, o, x, fv, info, out.iterations, out.funcCount, out.bracketx(1), out.bracketx(2), out.brackety(1), out.brackety(2));
      catch err
        fprintf(fid, '%d %d %d ERR %s\n', i, j, o, strtrim(err.message));
      end
    end
  end
end
fclose(fid);
