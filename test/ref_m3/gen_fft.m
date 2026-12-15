% Octave 8.4 ifft of complex matrices (what th_autocovariances.m does): ngrid x columns; run: octave gen_fft.m
randn("twister", 5);
fid = fopen('fft.txt','w');
for ngrid = [128 100 1000]
  for nc = [1 4]
    X = randn(ngrid, nc) + 1i*randn(ngrid, nc);
    Y = real(ifft(X))*(2*pi);
    fprintf(fid, 'F %d %d\n', ngrid, nc);
    fprintf(fid, '%.17g ', [real(X(:)); imag(X(:))]); fprintf(fid, '\n');
    fprintf(fid, '%.17g ', Y(:)); fprintf(fid, '\n');
  end
end
fclose(fid);
