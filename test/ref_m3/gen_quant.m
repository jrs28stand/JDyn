% Octave 8.4 quantile (default method 5) on vectors with and without NaN; run: octave gen_quant.m
rand("twister", 11); randn("twister", 11);
fid = fopen('quant.txt','w');
ns = [1 2 3 7 50 1001]; ps = [0 0.001 0.025 0.1 0.3 0.5 0.9 0.975 0.999 1 -0.1 1.2];
for n = ns
  for withnan = [0 1]
    x = randn(n,1)*3;
    if withnan && n >= 3, x([2 n]) = NaN; end
    if withnan && n == 3, x(3) = NaN; end
    if withnan && n==2, x(1)=NaN; end
    q = quantile(x, ps);
    fprintf(fid, 'V %d %d\n', n, withnan);
    fprintf(fid, '%.17g ', x); fprintf(fid, '\n');
    fprintf(fid, '%.17g ', ps); fprintf(fid, '\n');
    fprintf(fid, '%.17g ', q); fprintf(fid, '\n');
  end
end
fclose(fid);
