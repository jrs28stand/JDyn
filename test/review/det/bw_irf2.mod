var y x w; varexo e u; parameters a b; a=0.6; b=0.3; model; y = 0.1 + a*y(-1)^0.9 + b*x(-2) + e + 0.2*u(-1); x = 0.5*x(-1)+u+0.1*w^2; w = 0.4*w(-1)+0.2*y+0.1*u; end;
initval; y=0.3; x=0.1; w=0.2; e=0; u=0; end;
steady;
shocks; var e; stderr 0.05; var u; stderr 0.02; corr e,u=0.2; end;
init=dseries([0.3 0.1 0.2 0 0; 0.4 0.2 0.1 0.1 0; 0.35 0.15 0.2 0 0.1],2000Q1,{'y';'x';'w';'e';'u'});
base=dseries(0.02*ones(8,2),2000Q4,{'e';'u'});
[d,b,i]=backward_model_irf(init,base,{'e';'u'},{'y';'x'},8);
oo_.d1=d.e.data; oo_.d2=d.u.data; oo_.b=b.data; oo_.bn=b.name;
