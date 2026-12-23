var y (long_name='out'); varexo e; parameters r $\rho$; r=0.5;
model; y=r*y(-1)+e; end;
shocks; var e; stderr 0.1; end; steady; stoch_simul(order=1,irf=2,nograph);
estimated_params; r, normal_pdf, 0.5, 0.1; stderr e, inv_gamma_pdf, 0.1, 2; end;
varobs y;
write_latex_definitions;
write_latex_parameter_table;
write_latex_prior_table;
oo_.zz=1;
