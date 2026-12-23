function [ys,params,check]=sb15_check1_steadystate(ys,exo,M_,options_)
params=M_.params; check=0; bet=params(1); kap=params(2);
i=ys(strmatch('i',M_.endo_names,'exact'));
if i>0.4, check=1; end
pai=i; y=(1-bet)*pai/kap;
ys(1)=y; ys(2)=pai; ys(3)=i; ys(4)=0;
end
