addpath('/root/ref/dynare-7.2/matlab'); addpath('/root/ref/stubs');
global M_
M_.param_names = {'alp','bet','gam'};
fid = fopen('/tmp/r6/errors.tsv','w');
for lin = [0 1]
  o.linear = lin; o.qz_zero_threshold = 1e-6;
  for c = 0:1000
    info = [c 2.5 3.25];
    if c == 8, info = [8 1 3]; end
    try
      msg = get_error_message(info, o);
    catch err
      msg = ['ERROR:' err.message];
    end
    msg = strrep(strrep(msg, "\n", '\n'), "\t", '\t');
    fprintf(fid, '%d\t%d\t%s\n', lin, c, msg);
  end
end
% code 8 variants
o.linear=0; o.qz_zero_threshold=1e-6;
fprintf(fid, 'x8a\t%s\n', strrep(get_error_message([8 0],o), "\n", '\n'));
fprintf(fid, 'x8b\t%s\n', strrep(get_error_message([8],o), "\n", '\n'));
fclose(fid);
