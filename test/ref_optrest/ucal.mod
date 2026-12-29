var y; varexo e; parameters rho; rho=0.6;
model; y=rho*y(-1)+e; end;
shocks; var e; stderr 0.02; end;
varobs y;
estimated_params; rho, , , , beta_pdf, 0.5, 0.2; stderr e, , , , inv_gamma_pdf, 0.02, 2; end;
options_.use_calibration_initialization = 1;
options_.debug = 1;
estimation(datafile=data_ar, nograph, mode_compute=0, mh_replic=0, cova_compute=0);
fprintf('%.17g\n', oo_.likelihood_at_initial_parameters);
