function [ys,params,check]=m12_licss_steadystate(ys,exo,M_,options_)
params=M_.params; check=0;
if ~user_has_matlab_license('optimization_toolbox') || isoctave
 ys=1/(1-params(1));
else
 ys=0;
end
end
