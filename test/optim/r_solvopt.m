addpath('/root/ref/dynare-7.2/matlab'); addpath('/root/ref/dynare-7.2/matlab/optimization'); addpath('/root/ref/stubs'); dynare_config;
global CALLS; CALLS = zeros(0,4);
so = struct('minimizer_indicator',-1,'TolX',1e-6,'TolFun',1e-6,'MaxIter',15000,'verbosity',-1,'TolXConstraint',1.e-8,'SpaceDilation',2.5,'LBGradientStep',1.e-11);
[x,f,exitflag,n_f_evals,n_grad_evals,~,~,k,message] = solvopt([0.1;0.2;0.3;0.4], @tfun1, [], [], [], so);
printf('f=%.17g exitflag=%d nf=%d ng=%d k=%d ncalls=%d msg=%s\n', f, exitflag, n_f_evals, n_grad_evals, k, rows(CALLS), message);
save('-v7', 'solvopt_ref.mat', 'CALLS', 'x', 'f', 'exitflag', 'n_f_evals', 'n_grad_evals', 'k');
