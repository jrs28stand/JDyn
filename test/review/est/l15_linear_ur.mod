var tau x; varexo e u; parameters r c; r=0.5; c=0.3;
model(linear); tau=tau(-1)+e; x=r*x(-1)+c+u; end;
shocks; var e; stderr 0.3; var u; stderr 0.2; end;
steady;
