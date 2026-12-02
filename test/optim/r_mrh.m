addpath('/root/ref/dynare-7.2/matlab'); addpath('/root/ref/dynare-7.2/matlab/optimization'); addpath('/root/ref/stubs'); dynare_config;
x = [0.31; 0.12; 0.2; 0.9];
bounds = [-1 -1 -1 -1; 2 2 2 2]';
res = struct();
for hflag = [0 1]
  hi = struct('gstep', [1e-2 1], 'htol', 1e-5, 'htol_rel', NaN, 'h1', 1e-3*ones(4,1), 'robust', false);
  [hessian_mat, gg, htol1, ihh, hh_mat0, hh1, hess_info, fcount] = mr_hessian(x, @tobj2, 1e8, hflag, 1e-5, hi, bounds, [0.2;0.3;Inf;0.5], 0);
  res.(sprintf('h%d', hflag)) = struct('hessian_mat', hessian_mat, 'gg', gg, 'ihh', ihh, 'hh_mat0', hh_mat0, 'hh1', hh1, 'fcount', fcount, 'h1', hess_info.h1, 'htol', hess_info.htol);
  printf('hflag %d fcount %d\n', hflag, fcount);
end
h0 = res.h0; h1s = res.h1;
save('-v7', 'mrh_ref.mat', 'h0', 'h1s');
