var y; varexo e; parameters p; p=5;
model; (y-p)*(y-10)=0.1*(y(-1)-y)+e; end;
initval; y=6.5; end;
steady;
oo_.ss1=oo_.steady_state;
p=2;
steady;
