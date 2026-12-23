var y; varexo e; parameters a b; a=0.5; b=-0.4;
model; y=a*y(-1)+b*y(-2)+0.1*y(+1)+e; end;
shocks; var e; stderr 1; end; steady;
[ev,res]=check(M_,options_,oo_); oo_.n=numel(ev); oo_.m=sort(abs(ev)); oo_.r=double(res);
stoch_simul(order=1,irf=0,nograph);
oo_.c=max(abs(oo_.dr.eigval));
