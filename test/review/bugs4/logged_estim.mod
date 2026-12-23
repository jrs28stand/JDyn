// stoch_simul(loglinear), estimation, stoch_simul(loglinear): estimation clears options_.logged_steady_state for good
var y w; varexo e u; parameters a b m;
a = 0.6; b = 0.3; m = 3;
model; y - m = a*(y(-1) - m) + 0.1*e; w - 2 = b*(w(-1) - 2) + 0.1*u; end;
steady_state_model; y = m; w = 2; end;
shocks; var e; stderr 1; var u; stderr 1; end;
steady;
stoch_simul(order=1, irf=0, noprint, loglinear); oo_.s1 = oo_.steady_state;
estimated_params; a, 0.5, -0.99, 0.99, uniform_pdf, , , -0.99, 0.99; end;
varobs y;
estimation(datafile='pos.csv', mode_compute=4, order=1, mh_replic=0, plot_priors=0, nodisplay, nograph); oo_.s2 = oo_.steady_state; oo_.f2 = options_.logged_steady_state;
stoch_simul(order=1, irf=0, noprint, loglinear); oo_.s3 = oo_.steady_state; oo_.f3 = options_.logged_steady_state;
stoch_simul(order=1, irf=0, noprint, loglinear); oo_.s4 = oo_.steady_state;
estimation(datafile='pos.csv', mode_compute=0, order=1, mh_replic=0, plot_priors=0, nodisplay, nograph, smoother) y w; oo_.s5 = oo_.steady_state; oo_.f5 = options_.logged_steady_state;
stoch_simul(order=1, irf=0, noprint); oo_.s6 = oo_.steady_state;
