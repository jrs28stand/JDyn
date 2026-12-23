function [ys,params,check]=cell2_steadystate(ys,exo,M_,options_)
check=0; params=M_.params; q=cell2struct(num2cell(params),M_.param_names,1); alp=q.alp; bet=q.bet; del=q.del; k=((1/bet-1+del)/alp)^(1/(alp-1)); y=k^alp;
ys=[y-del*k; y; k; 0];
end
