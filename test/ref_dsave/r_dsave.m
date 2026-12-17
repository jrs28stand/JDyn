% Octave 8.4 + Dynare 7.2's dseries class: the MAT-file `save` writes for a dseries and a dates object (test/test_dsave.jl).
% Run from this folder: GLIBC_TUNABLES=glibc.rtld.execstack=2 octave --no-gui --eval "addpath /root/ref/dynare-7.2/matlab; dynare_config; r_dsave"
ts = dseries([1 2 3; 4 5 6; 7 8 9.5; NaN 11 12], dates('2000M11'), {'b','a_x','c'}, {'\beta','a_x','c'});
ts = ts.log();
ts = ts.tag('type');
ts = ts.tag('type', 'b', 'Flow');
ts = ts.tag('type', 'c', 'Stock');
ts = ts.tag('unit');
ts = ts.tag('unit', 'a_x', 'EUR');
q = dseries([1; 2], dates('1999Q4'), 'y');
e = dseries();
d = dates('2001Q1'):dates('2001Q4');
tsdata = ts.data; tsnames = ts.name; tstex = ts.tex; tsops = ts.ops; tsfreq = ts.dates.freq; tstime = ts.dates.time;
save('-mat', 'dsave_octave.mat', 'ts', 'q', 'e', 'd');
