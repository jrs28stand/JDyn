% prints x, fval, info and output of fsolve for several problems and option sets (%.17g), and the number of calls of the function
function r6probe()
global NFEV;
pr = @r6report;
NFEV = 0; o = optimset('Display','Final','TolX',1e-10,'TolFun',1e-10);
[x, f, info, out] = fsolve(@r6f1, 0.2, o); pr('collard', x, f, info, out);
NFEV = 0; [x, f, info, out] = fsolve(@r6f2, [0.5; 2.0; 2.5]); pr('f2default', x, f, info, out);
NFEV = 0; o = optimset('FinDiffType','central');
[x, f, info, out] = fsolve(@r6f2, [0.5; 2.0; 2.5], o); pr('f2central', x, f, info, out);
NFEV = 0; o = optimset('AutoScaling','on','TolX',1e-9,'TolFun',1e-9);
[x, f, info, out] = fsolve(@r6f2, [0.5; 2.0; 2.5], o); pr('f2autoscale', x, f, info, out);
NFEV = 0; o = optimset('Updating','on','MaxIter',50);
[x, f, info, out] = fsolve(@r6f2, [0.5; 2.0; 2.5], o); pr('f2updating', x, f, info, out);
NFEV = 0; o = optimset('Jacobian','on');
[x, f, info, out] = fsolve(@r6f3, [-1, 1, 2, -1], o); pr('f3jacobian', x, f, info, out);
NFEV = 0; [x, f, info, out] = fsolve(@r6f3, [-1; 1; 2; -1]); pr('f3fd', x, f, info, out);
NFEV = 0; o = optimset('MaxIter', 3);
[x, f, info, out] = fsolve(@r6f2, [0.5; 2.0; 2.5], o); pr('f2maxiter3', x, f, info, out);
NFEV = 0; o = optimset('TypicalX', [1; 10; 5], 'TolFun', 1e-12, 'TolX', 1e-12);
[x, f, info, out] = fsolve(@r6f2, [0.5; 2.0; 2.5], o); pr('f2typicalx', x, f, info, out);
end
