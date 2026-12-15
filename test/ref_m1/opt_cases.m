% Octave 8.4 + optim 1.6.2 reference for test/test_m1.jl: fminsearch, fminunc, fmincon called from MATLAB code
pkg load optim;
f = @(x) (1-x(1))^2 + 100*(x(2)-x(1)^2)^2 + 0.5*sin(x(1)*x(2));
fid = fopen('opt_ref.txt', 'w');
w = @(name, v) fprintf(fid, '%s %s\n', name, sprintf('%.17g ', v));
[x, fv, e, o] = fminsearch(f, [-1.2; 1]);               w('fs1', [x(:)', fv, e, o.iterations, o.funcCount]);
opt = optimset('TolX', 1e-8, 'TolFun', 1e-9, 'MaxIter', 2000, 'MaxFunEvals', 5000);
[x, fv, e, o] = fminsearch(f, [-1.2 1], opt);           w('fs2', [x(:)', fv, e, o.iterations, o.funcCount]);
[x, fv, e, o] = fminunc(f, [-1.2; 1]);                  w('fu1', [x(:)', fv, e, o.iterations, o.successful, o.funcCount]);
opt = optimset('MaxFunEvals', 100000, 'TolFun', 1e-8, 'TolX', 1e-6, 'FinDiffType', 'central');
[x, fv, e, o] = fminunc(f, [-1.2; 1], opt);             w('fu2', [x(:)', fv, e, o.iterations, o.successful, o.funcCount]);
opt = optimset('display', 'off', 'MaxFunEvals', 100000, 'TolFun', 1e-8, 'TolX', 1e-6, 'Algorithm', 'active-set');
[x, fv, e, o] = fmincon(f, [-1.2; 1], [], [], [], [], [-2; -2], [0.5; 2], [], opt);  w('fc1', [x(:)', fv, e, o.niter, o.nobjf]);
[x, fv, e, o] = fmincon(f, [0.3; 0.3], [], [], [], [], [], [], [], opt);             w('fc2', [x(:)', fv, e, o.niter, o.nobjf]);
fclose(fid);
