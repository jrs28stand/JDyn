var y x2; varexo x w; parameters a b; a=0.5; b=1;
model; y=a*y(-1)+x^2+w; x2=b*y^2+0.1*x2(-1); end;
initval; x=1; w=0.5; y=3; x2=9; end;
steady;
endval; x=2; w=1; y=8; x2=60; end;
homotopy_setup(from_initval_to_endval); b, 1, 2; end;
steady(homotopy_mode=1,homotopy_steps=7);
