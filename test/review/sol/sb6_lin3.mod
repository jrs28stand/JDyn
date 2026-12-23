var y k; varexo e; parameters r s; r=0.5; s=0.9;
model(linear); y=r*y(-1)+e+0.1*k(+1); k=0.3*y+0.2*k(-1); end;
shocks; var e; stderr 1; end;
stoch_simul(order=3,irf=2,nograph) y;
