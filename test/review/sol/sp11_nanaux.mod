var y x; varexo e; parameters r; r=0.5;
model; y=r*y(-1)+e+0.1; x=1/y(-2)+0.2*log(y(-3)); end;
steady;
