% Octave 8.4 values for test_m3.jl (elementary functions, nthroot, normpdf); run: octave gen_elem.m
pkg load statistics
rand("twister", 7); x = (rand(40,1)-0.5)*1.9; y = exp(rand(40,1)*6-2); z = (rand(40,1)-0.5)*6;
fid = fopen('elem.txt','w');
function wr(fid, nm, a, b, r)
  for i=1:numel(r), fprintf(fid, '%s %.17g %.17g %.17g\n', nm, a(i), b(i), r(i)); end
end
for n = [2 3 4 5 7 -2 -3 -5 1]
  r = nthroot(y, n); wr(fid, sprintf('nthroot%d',n), y, y*0+n, r);
  nn = n*(mod(n,2)==1) + 3*(mod(n,2)==0); r = nthroot(z, nn); wr(fid, sprintf('nthrootneg%d',n), z, z*0+nn, r);
end
r = normpdf(z); wr(fid, 'normpdf1', z, z*0, r);
r = normpdf(z, 0.3, 1.7); wr(fid, 'normpdf3', z, z*0+1.7, r);
r = normcdf(z); wr(fid, 'normcdf1', z, z*0, r);
r = norminv(rand(40,1)); wr(fid, 'dummy', r, r, r);
fclose(fid);
fid = fopen('elem_fn.txt','w');
fns = {'sin','cos','tan','asin','acos','atan','sinh','cosh','tanh','asinh','expm1','log1p','erf','erfc','cbrt','gamma','gammaln'};
for k=1:numel(fns)
  f = str2func(fns{k});
  if any(strcmp(fns{k},{'gamma','gammaln'})), zz = y; else zz = x; end
  r = f(zz); wr(fid, fns{k}, zz, zz, r);
end
zz = y+1; wr(fid, 'acosh', zz, zz, acosh(zz)); wr(fid, 'atanh', x, x, atanh(x));
fclose(fid);
fid = fopen('norminv.txt','w');
pp = [1e-12 1e-9 1e-6 0.001 0.02 0.0485 0.0486 0.3 0.5 0.7 0.95 0.9515 0.999 1-1e-9 1-1e-12 0 1 -0.1 1.1 NaN];
for sg = [1 2.5]
  for mu = [0 -1.3]
    r = norminv(pp, mu, sg);
    for i=1:numel(pp), fprintf(fid, '%.17g %.17g %.17g %.17g\n', pp(i), mu, sg, r(i)); end
  end
end
r = norminv(pp); for i=1:numel(pp), fprintf(fid, '%.17g 0 1 %.17g\n', pp(i), r(i)); end
r = norminv(pp, 0, 0); for i=1:numel(pp), fprintf(fid, '%.17g 0 0 %.17g\n', pp(i), r(i)); end
fclose(fid);
