var y x2; varexo x w; parameters a b h; a=0.5; b=1; h=2;
model; y=a*y(-1)+x^2+w; x2=b*y^2+0.1*x2(-1); end;
initval; x=1; w=0.5; y=3; x2=9; end;
homotopy_setup; x, 1, h; b, h-1, h/4+1; end;
h=3;
steady(homotopy_mode=2,homotopy_steps=5);
stoch_simul(order=1,irf=0,nomoments,nograph);
