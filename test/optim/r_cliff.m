addpath('/root/ref/dynare-7.2/matlab'); addpath('/root/ref/dynare-7.2/matlab/optimization'); addpath('/root/ref/stubs'); dynare_config;
global CALLS; CALLS = zeros(0,4);
rand('twister', 0); randn('state', 0);
[fh,xh,gh,H,itct,fcount,retcodeh,message] = csminwel1(@tobj, [0.1;0.2;0.3;0.4], 1e-4*eye(4), [], 1e-7, 200, 2, 1e-6, true, false);
printf('fh=%.17g itct=%d fcount=%d retcode=%d  ncalls=%d\n', fh, itct, fcount, retcodeh, rows(CALLS));
printf('next rand after run: %.17g\n', rand);
save('-v7', 'csminwel_cliff.mat', 'CALLS', 'fh', 'xh', 'itct', 'fcount', 'retcodeh');
nextrand = rand; save('-append', '-v7', 'csminwel_cliff.mat', 'nextrand');
