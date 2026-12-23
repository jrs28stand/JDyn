var y p yo; varexo e u; parameters a b; a=0.7; b=0.4; model; y=a*y(-1)+0.1*y(-1)^2+e; p=b*p(-1)+0.3*y+u; yo=y+0.3; end;
steady_state_model; y=0; p=0; yo=0.3; end;
shocks; var e; stderr 0.3; var u; stderr 0.2; end;
varobs yo p;
estimated_params; a, 0.7, beta_pdf, 0.7, 0.1; b, 0.4, beta_pdf, 0.4, 0.1; end;
options_.order=1;
shock_decomposition(parameter_set=prior_mode,datafile=d,nograph) y yo;
