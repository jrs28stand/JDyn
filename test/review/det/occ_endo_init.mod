var y r rn a; varexo e; parameters rlb; rlb=-0.01;
model; y = y(+1) - 0.5*(r-0.2*y(+1)) + a; rn = 0.5*rn(-1)+0.75*y; [name='rate',relax='elb'] r = rn; [name='rate',bind='elb'] r = rlb; a = 0.8*a(-1)+e; end;
occbin_constraints; name 'elb'; bind rn < rlb; relax rn > rlb; end;
steady_state_model; y=0; r=0; rn=0; a=0; end; steady;
shocks; var e; stderr 0.01; end;
shocks(surprise); var e; periods 1; values -0.03; end;
occbin_setup(simul_periods=20);
options_.occbin.simul.endo_init=[0;0;0;-0.02];
occbin_solver;
