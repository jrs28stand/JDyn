addpath('/root/ref/dynare-7.2/matlab'); addpath('/root/ref/dynare-7.2/matlab/optimization'); addpath('/root/ref/stubs'); dynare_config;
global CALLS; CALLS = zeros(0,4);
rand('twister', 0); randn('state', 0);
opt = struct('neps',10,'maximizer_indicator',0,'rt',0.10,'MaxIter',100000,'verbosity',0,'TolFun',1.0e-8,'initial_temperature',15,'ns',10,'nt',10,'step_length_c',0.1*ones(4,1),'initial_step_length',1*ones(4,1));
lb = [-2;-1;-3;-2]; ub = [1;2;3;4];
[xopt, fopt, exitflag, nacc, ntot, noob, t, vm, message] = simulated_annealing(@(x) tfun1(x), [0.1;0.2;0.3;0.4], opt, lb, ub);
printf('fopt=%.17g exitflag=%d nacc=%d ntot=%d noob=%d ncalls=%d msg=%s\n', fopt, exitflag, nacc, ntot, noob, rows(CALLS), message);
nextrand = rand;
save('-v7', 'sa_ref.mat', 'CALLS', 'xopt', 'fopt', 'exitflag', 'nacc', 'ntot', 'noob', 't', 'vm', 'nextrand');
