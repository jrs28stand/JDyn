%test whether forecast for AR1 is correct
// Endogenous variables: consumption and capital
var junk A junk2;

// Exogenous variable: technology level
varexo epsilon;
varexo_det eps_det;
// Parameters declaration and calibration
parameters rho;

rho=0.9;

// Equilibrium conditions
model;
  A= rho*A(-1)+epsilon + eps_det;
  junk=0.9*junk(+1)^2;
  junk2=0.9*junk2(-1);
end;

steady_state_model;
  A = 0;
  junk=0;
  junk2=0;
end;
steady;

// Declare a positive technological shock in period 1
shocks;
  var epsilon=0.01^2;
end;

stoch_simul(order=2,irf=0,nograph,noprint);

options_.forecast_replic=1000;
forecast(periods=100,conf_sig=0.95) A;
%% get theoretical forecast error variance for AR(1) process:
var_analytical=NaN(1+100,1);
var_analytical(1,1)=0; %zero variance in initial period
for ii=1:100
    var_analytical(ii+1,1)=var_analytical(ii,1)+(rho^(ii-1))^2*0.01^2;
end
std_analytical=sqrt(var_analytical);

fc=oo_.forecast; save('fc1.mat','fc');
