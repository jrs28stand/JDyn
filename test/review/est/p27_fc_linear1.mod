var y pi x; varexo e u; parameters a b; a=0.7; b=0.4; model(linear); y=a*y(-1)+e; pi=b*pi(-1)+0.3*y+u; x=y+pi; end;
shocks; var e; stderr 0.3; var u; stderr 0.2; end;
histval; y(0)=1; end;
stoch_simul(order=1,irf=0,noprint,nograph);
forecast(periods=5,nograph) y x;
