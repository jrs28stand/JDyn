var x w c y junk; varexo e u; parameters rho a g b; rho=0.8; a=0.5; g=0.004; b=0.3;
model; x=rho*x(-1)+e; w=a*w(-1)+0.3*x(-1)+u; c=x+b*w; y=0.4*x-w+0.5*u; junk=0.9*junk(+1); end;
steady_state_model; x=0; w=0; c=0; y=0; junk=0; end;
shocks; var e; stderr 0.02; var u; stderr 0.01; var c; stderr 0.01; var y; stderr 0.012; end;
varobs c y; estimated_params; rho, beta_pdf, 0.8, 0.05; a, beta_pdf, 0.5, 0.1; end;
heteroskedastic_shocks; var e; periods 1:4 16:25; scales 3 2; var u; periods 22:30; values 0; end;
observation_trends; c (g); y (g*rho); end;
