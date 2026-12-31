var y pi r a; varexo e u; parameters rho kap phi sig cbar; rho=0.7; kap=0.2; phi=1.5; sig=1; cbar=0;
model; y=y(+1)-sig*(r-pi(+1))+a; pi=0.99*pi(+1)+kap*y+u; r=phi*pi+0.3*y+0.5*r(-1)+cbar; a=rho*a(-1)+e; end;
steady_state_model; a=0; pi=-cbar/(phi+0.3*0.01/kap-0.5); y=0.01*pi/kap; r=pi; end;
shocks; var e; stderr 0.1; var u; stderr 0.05; end;
varobs y r;
estimated_params; rho,0.6,beta_pdf,0.6,0.1; stderr e,0.12,inv_gamma_pdf,0.1,2; end;
shock_decomposition(datafile='sd.csv',parameter_set=calibration,nograph) y r;
estimation(datafile='sd.csv',mode_compute=0,mh_replic=0,nograph,smoother,first_obs=4) y a;
