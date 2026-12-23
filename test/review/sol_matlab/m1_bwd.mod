var y k; varexo e; parameters r; r=0.5;
model; y=r*y(-1)+e+0.1*y(-1)^2; k=0.3*exp(y)+0.2*k(-1); end;
initval; y=0; k=0.375; end; steady; shocks; var e; stderr 0.1; end;
ic=dseries([0.1 0.3 0],'2000Q1',{'y','k','e'});
M2=M_; M2.params(1)=0.7;
[s,oo2,er]=simul_backward_nonlinear_model(ic,4,options_,M2,oo_,[0.1;0;0.2;0]);
oo_.a=s.data; oo_.b=oo2.endo_simul; oo_.c=double(er); oo_.p=M_.params;
