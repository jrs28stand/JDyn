var y i in_; varexo e; parameters r s; r=0.8; s=0.05;
model; y=r*y(-1)-0.1*i+e; in_=0.5*y; [name='z',relax='zlb'] i=in_; [name='z',bind='zlb'] i=-0.01; end;
occbin_constraints; name 'zlb'; bind in_<-0.01; relax in_>-0.01; end;
steady;
shocks(surprise); var e; periods 1; values (-s); end;
s=0.1; shocks(surprise,overwrite); var e; periods 2; values (-2*s); end;
occbin_setup(simul_periods=20,simul_check_ahead_periods=50);
occbin_solver;
