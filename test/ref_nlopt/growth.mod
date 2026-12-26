var c k z y; varexo e u; parameters rho a be de g; rho=0.8; a=0.36; be=0.98; de=0.1; g=0.004;
model; 1/c=be/c(+1)*(a*exp(z(+1))*k^(a-1)+1-de); c+k=exp(z)*k(-1)^a+(1-de)*k(-1)+u; z=rho*z(-1)+e; y=exp(z)*k(-1)^a; end;
steady_state_model; z=0; k=((1/be-1+de)/a)^(1/(a-1)); c=k^a-de*k; y=k^a; end;
shocks; var e; stderr 0.02; var u; stderr 0.01; var c; stderr 0.01; var y; stderr 0.01; end;
varobs c y; estimated_params; rho, beta_pdf, 0.8, 0.05; a, beta_pdf, 0.36, 0.02; end;
heteroskedastic_shocks; var e; periods 1:4 16:25; scales 3 2; var u; periods 22:30; values 0; end;
observation_trends; c (g); y (g*rho); end;
