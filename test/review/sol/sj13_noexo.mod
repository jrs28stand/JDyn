var y k; parameters r; r=0.5;
model; y=r*y(-1)+0.2; k=0.3*y+0.2*k(+1); end;
initval; y=1; k=1; end;
steady; check;
