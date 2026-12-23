var y k; varexo e; parameters r m; r=0.5; m=2;
model; y=m*(1-r)+r*y(-1)+e; k=0.3*y+0.2*k(-1)+0.1*y^2; end;
steady_state_model; y=m; k=(0.3*m+0.1*m^2)/0.8; end;
shocks; var e; stderr 1; end;
