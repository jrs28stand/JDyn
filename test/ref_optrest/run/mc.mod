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
options_.ep.periods=20;
x0=[oo_.steady_state*1.01, oo_.steady_state*0.98, oo_.steady_state];
ex=zeros(4,1,3); ex(:,1,1)=[.01;.02;0;-.01]; ex(:,1,2)=[-.01;.02;.03;-.01]; ex(1,1,3)=.05;
A=extended_path_mc([],3,2,[],options_,M_,oo_);
B=extended_path_mc(x0,4,3,ex,options_,M_,oo_);
C=extended_path_mc(x0(:,2),3,2,[],options_,M_,oo_);

