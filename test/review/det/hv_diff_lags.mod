var y d; varexo e u; model; y=0.5*y(-1)+0.2*y(+1)+e+0.1*u(-2)+0.1*y(-3); d=diff(y)+0.1*diff(diff(y(-1)))+0.1*log(2+y(-1))+EXPECTATION(-1)(y*d(+1)); end;
initval; y=0; d=0.0693147180559945; end;
steady; shocks; var e; stderr 0.1; var u; stderr 0.1; end;
histval; y(0)=0.3; y(-1)=0.2; y(-2)=0.1; y(-3)=0.05; u(0)=0.2; u(-1)=0.1; end;
stoch_simul(order=1,irf=0,periods=120,noprint);
forecast(periods=4) y d;
