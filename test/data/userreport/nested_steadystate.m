function [ys,params,check]=nested_steadystate(ys,exo,M_,options_)
check=0; params=M_.params; alp=params(1); bet=params(2); del=params(3); k=((1/bet-1+del)/alp)^(1/(alp-1)); y=k^alp;
ys=[f(y); y; k; 0];
 function r=f(q)
  r=q-del*k;
 end
end
