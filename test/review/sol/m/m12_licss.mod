var y; varexo e; parameters r; r=0.5; model; y=1+r*y(-1)+e; end; steady; shocks; var e; stderr 1; end; stoch_simul(order=1,irf=0,nograph);
