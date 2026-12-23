var y k; varexo e; varexo_det g; parameters a; a=0.5;
model; y=a*y(-1)+e+g; k=0.3*k(-1)+y^2; end;
initval; y=1; k=1; g=0; end;
homotopy_setup; g, 0, 1; end;
steady(homotopy_mode=1,homotopy_steps=4);
