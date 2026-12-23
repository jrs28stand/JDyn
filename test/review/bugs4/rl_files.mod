// three files of draws per chain: Dynare's Raftery-Lewis diagnostic reads the last one
var y; varexo e; parameters a;
a = 0.6;
model(linear); y = a*y(-1) + e; end;
shocks; var e; stderr 1; end;
estimated_params; a, 0.5, -0.99, 0.99, uniform_pdf, , , -0.99, 0.99; end;
varobs y;
options_.MaxNumberOfBytes = 8*3*1000;
estimation(datafile='trend.csv', mode_compute=4, plot_priors=0, mh_replic=2500, mh_nblocks=1, mh_jscale=1.5, nograph, nodisplay, raftery_lewis_diagnostics) y;
