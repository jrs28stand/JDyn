// Dynare's ms-sbvar/test_lower_cholesky.mod
var R Pie Y;
varobs Y Pie R;
svar_identification;
lower_cholesky;
end;
sbvar(datafile=msdata,freq=4,initial_year=1959,final_year=2005,nlags=4);
