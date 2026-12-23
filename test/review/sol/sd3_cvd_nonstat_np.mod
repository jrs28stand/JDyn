var y w v; varexo e u; parameters a; a=0.7; model(linear); y=a*y(-1)+e; w=w(-1)+y+u; v=w+y; end;
shocks; var e; stderr 0.3; var u; stderr 0.2; end;
stoch_simul(order=1,irf=0,conditional_variance_decomposition=[1 4],noprint,nograph) w v;
