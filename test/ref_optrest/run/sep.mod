var c k z; varexo e; parameters alph delt bet rh;
alph=.36; delt=.025; bet=.99; rh=.9;
model;
c+k=exp(z)*k(-1)^alph+(1-delt)*k(-1);
1/c=bet*(exp(z(+1))*alph*k^(alph-1)+1-delt)/c(+1);
z=rh*z(-1)+e;
end;
steady_state_model; z=0; k=((1/bet-1+delt)/alph)^(1/(alph-1)); c=k^alph-delt*k; end;
steady;
shocks; var e; stderr 0.02; end;
options_.ep.periods=6;
options_.ep.solve_algo=0;
try
extended_path(periods=2,order=1);
R.full0=oo_.endo_simul; R.full0_s=oo_.extended_path.status;
catch e
 disp(['PROBE full0 ' e.message]); end
options_.ep.solve_algo=1;
try
extended_path(periods=2,order=1);
R.full1=oo_.endo_simul; R.full1_s=oo_.extended_path.status;
catch e
 disp(['PROBE full1 ' e.message]); end
options_.ep.solve_algo=2;
try
extended_path(periods=2,order=1);
R.full2=oo_.endo_simul; R.full2_s=oo_.extended_path.status;
catch e
 disp(['PROBE full2 ' e.message]); end
options_.ep.solve_algo=3;
try
extended_path(periods=2,order=1);
R.full3=oo_.endo_simul; R.full3_s=oo_.extended_path.status;
catch e
 disp(['PROBE full3 ' e.message]); end
options_.ep.solve_algo=4;
try
extended_path(periods=2,order=1);
R.full4=oo_.endo_simul; R.full4_s=oo_.extended_path.status;
catch e
 disp(['PROBE full4 ' e.message]); end
options_.ep.solve_algo=6;
try
extended_path(periods=2,order=1);
R.full6=oo_.endo_simul; R.full6_s=oo_.extended_path.status;
catch e
 disp(['PROBE full6 ' e.message]); end
options_.ep.solve_algo=12;
try
extended_path(periods=2,order=1);
R.full12=oo_.endo_simul; R.full12_s=oo_.extended_path.status;
catch e
 disp(['PROBE full12 ' e.message]); end
options_.ep.solve_algo=13;
try
extended_path(periods=2,order=1);
R.full13=oo_.endo_simul; R.full13_s=oo_.extended_path.status;
catch e
 disp(['PROBE full13 ' e.message]); end
options_.ep.solve_algo=14;
try
extended_path(periods=2,order=1);
R.full14=oo_.endo_simul; R.full14_s=oo_.extended_path.status;
catch e
 disp(['PROBE full14 ' e.message]); end
options_.ep.solve_algo=0;
try
extended_path(periods=2,order=1,tree=sparse);
R.sparse0=oo_.endo_simul; R.sparse0_s=oo_.extended_path.status;
catch e
 disp(['PROBE sparse0 ' e.message]); end
options_.ep.solve_algo=1;
try
extended_path(periods=2,order=1,tree=sparse);
R.sparse1=oo_.endo_simul; R.sparse1_s=oo_.extended_path.status;
catch e
 disp(['PROBE sparse1 ' e.message]); end
options_.ep.solve_algo=2;
try
extended_path(periods=2,order=1,tree=sparse);
R.sparse2=oo_.endo_simul; R.sparse2_s=oo_.extended_path.status;
catch e
 disp(['PROBE sparse2 ' e.message]); end
options_.ep.solve_algo=3;
try
extended_path(periods=2,order=1,tree=sparse);
R.sparse3=oo_.endo_simul; R.sparse3_s=oo_.extended_path.status;
catch e
 disp(['PROBE sparse3 ' e.message]); end
options_.ep.solve_algo=4;
try
extended_path(periods=2,order=1,tree=sparse);
R.sparse4=oo_.endo_simul; R.sparse4_s=oo_.extended_path.status;
catch e
 disp(['PROBE sparse4 ' e.message]); end
options_.ep.solve_algo=6;
try
extended_path(periods=2,order=1,tree=sparse);
R.sparse6=oo_.endo_simul; R.sparse6_s=oo_.extended_path.status;
catch e
 disp(['PROBE sparse6 ' e.message]); end
options_.ep.solve_algo=12;
try
extended_path(periods=2,order=1,tree=sparse);
R.sparse12=oo_.endo_simul; R.sparse12_s=oo_.extended_path.status;
catch e
 disp(['PROBE sparse12 ' e.message]); end
options_.ep.solve_algo=13;
try
extended_path(periods=2,order=1,tree=sparse);
R.sparse13=oo_.endo_simul; R.sparse13_s=oo_.extended_path.status;
catch e
 disp(['PROBE sparse13 ' e.message]); end
options_.ep.solve_algo=14;
try
extended_path(periods=2,order=1,tree=sparse);
R.sparse14=oo_.endo_simul; R.sparse14_s=oo_.extended_path.status;
catch e
 disp(['PROBE sparse14 ' e.message]); end

