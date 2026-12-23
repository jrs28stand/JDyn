// two observation_trends blocks: Dynare keeps y's trend of the first beside w's of the second
var y w; varexo e u; parameters a b;
a = 0.6; b = 0.3;
model(linear); y = a*y(-1) + e; w = b*w(-1) + u; end;
shocks; var e; stderr 1; var u; stderr 1; end;
varobs y w;
observation_trends; y (0.05); end;
observation_trends; w (-0.02); end;
calib_smoother(datafile='trend.csv') y w;
