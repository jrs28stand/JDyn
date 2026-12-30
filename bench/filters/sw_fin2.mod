// Benchmark model of the filters with a bound: test/obc/obc_sw_zlb.mod (Smets-Wouters with a lower bound on the policy rate) with a small made-up financial block:
// 39 variables, 16 states, 10 shocks, 10 observed series. See test/obc/obc_sw_zlb.mod for the origin and the licence (GPL-3.0-or-later).
var labobs 
 robs 
 pinfobs 
 dy 
 dc 
 dinve 
 dw 
 ewma 
 epinfma 
 ygap 
 mc 
 zcap 
 rk 
 k 
 pk 
 c 
 inve 
 y 
 lab 
 pinf 
 w 
 r 
 rnot 
 rlag 
 a 
 b 
 g 
 qs 
 ms 
 spinf 
 sw 
 kp 
 fsh spread nw credit tprem dcredit fcond
 ;
varexo ea 
 eb 
 eg 
 eqs 
 em 
 epinf 
 ew 
 es en ec
 ;
parameters curvw 
 cgy 
 curvp 
 constelab 
 constepinf 
 constebeta 
 calfa 
 czcap 
 csadjcost 
 ctou 
 csigma 
 chabb 
 cfc 
 cindw 
 cprobw 
 cindp 
 cprobp 
 csigl 
 clandaw 
 crpi 
 crdy 
 cry 
 crr 
 crhoa 
 crhob 
 crhog 
 crhoqs 
 ctrend 
 cg 
 rlb 
 inomobszlb 
cpie //gross inflation rate
cgamma // gross growth rate
cbeta //discount factor
clandap // fixed cost share/gross price markup
cbetabar // growth-adjusted discount factor in Euler equation
cr // steady state gross real interest rate
crk // R^k_{*}: steady state rental rate
cw // steady state real wage
cikbar // (1-k_1) in equation LOM capital, equation (8)
cik // i_k: investment-capital ratio
clk // labor to capital ratio
cky // k_y: steady state output ratio
ciy // investment-output ratio
ccy // consumption-output ratio
crkky // z_y=R_{*}^k*k_y
cwhlc // W^{h}_{*}*L_{*}/C_{*} used in c_2 in equation (2)
cwly // unused parameter
conster
fspr fnw fcr ftp fq;
ctou=.025;
clandaw=1.5;
cg=0.18;
curvp=10;
curvw=10;
inomobszlb=1;
rlb=1.75;
calfa=.24;
cbeta=.9995;
csigma=1.5;
cfc=1.5;
cgy=0.51;
csadjcost= 6.0144;
chabb= 0.6361;
cprobw=0.9;
csigl= 1.9423;
cprobp=0.92;
cindw= 0.3243;
cindp= 0.47;
czcap= 0.2696;
crpi= 1.488;
crr=0.6;
cry= 0.0593;
crdy= 0.2347;
crhoa= 0.9977;
crhob= 0.5799;
crhog= 0.9957;
crhoqs= 0.7165;
constelab=0;
constepinf=0.7;
constebeta=0.7420;
ctrend=0.3982;
fspr=0.05; fnw=0.9; fcr=0.85; ftp=0.8; fq=0.3;
shocks;
var ea;
stderr 0.1847;
var eb;
stderr 0.14;
var eg;
stderr 0.2436;
var eqs;
stderr 0.2407;
var em;
stderr 0.09588;
var epinf;
stderr 0.0582;
var ew;
stderr 0.08356;
var es; stderr 0.048;
var en; stderr 0.32;
var ec; stderr 0.24;
end;
model;
[name='FOC labor with mpl expressed as function of rk and w, SW Equation (9)']
mc = calfa*rk+(1-calfa)*(w) - 1*a - 0*(1-calfa)*a ;
[name='FOC capacity utilization, SW Equation (7)']
zcap = (1/(czcap/(1-czcap)))* rk ;
[name='Firm FOC capital, SW Equation (11)']
rk = w+lab-k + 0.005*lab*rk;
[name='Definition capital services, SW Equation (6)']
k = kp(-1)+zcap ;
[name='Investment Euler Equation, SW Equation (3)']
inve = -0.0002*inve^2 + 0.002*qs*inve + (1/(1+cbetabar*cgamma))* (inve(-1) + cbetabar*cgamma*inve(1)+(1/(cgamma^2*csadjcost))*pk ) +qs ;
[name='Arbitrage equation value of capital, SW Equation (4)']
pk = -r+pinf(1)-0*b - fcond
+ (1/((1-chabb/cgamma)/(csigma*(1+chabb/cgamma))))*b
+ (crk/(crk+(1-ctou)))*rk(1)
+ ((1-ctou)/(crk+(1-ctou)))*pk(1) ;
[name='Consumption Euler Equation, SW Equation (2)']
c = -0.0005*c^2 + 0.002*b*c + (chabb/cgamma)/(1+chabb/cgamma)*c(-1)
+ (1/(1+chabb/cgamma))*c(+1)
+((csigma-1)*cwhlc/(csigma*(1+chabb/cgamma)))*(lab-lab(+1))
- (1-chabb/cgamma)/(csigma*(1+chabb/cgamma))*(r-pinf(+1) + 0*b) +b ;
[name='Aggregate Resource Constraint, SW Equation (1)']
y = ccy*c+ciy*inve+g + 1*crkky*zcap ;
[name='Aggregate Production Function, SW Equation (5)']
y = cfc*( calfa*k+(1-calfa)*lab +a ) + 0.0005*y*lab;
[name='New Keynesian Phillips Curve, SW Equation (10)']
pinf = 0.002*pinf*mc + 0.004*pinf^2 + (1/(1+cbetabar*cgamma*cindp)) * ( cbetabar*cgamma*pinf(1) +cindp*pinf(-1)
+((1-cprobp)*(1-cbetabar*cgamma*cprobp)/cprobp)/((cfc-1)*curvp+1)*(mc) ) + spinf ;
[name='Wage Phillips Curve, SW Equation (13), with (12) plugged for mu_w']
w = (1/(1+cbetabar*cgamma))*w(-1)
+(cbetabar*cgamma/(1+cbetabar*cgamma))*w(1)
+(cindw/(1+cbetabar*cgamma))*pinf(-1)
-(1+cbetabar*cgamma*cindw)/(1+cbetabar*cgamma)*pinf
+(cbetabar*cgamma)/(1+cbetabar*cgamma)*pinf(1)
+(1-cprobw)*(1-cbetabar*cgamma*cprobw)/((1+cbetabar*cgamma)*cprobw)*(1/((clandaw-1)*curvw+1))*
(csigl*lab + (1/(1-chabb/cgamma))*c - ((chabb/cgamma)/(1-chabb/cgamma))*c(-1) -w)
+ 1*sw ;
[name='Taylor rule, SW Equation (14)']
rnot = crpi*(1-crr)*pinf
 +cry*(1-crr)*ygap
 +crdy*(ygap-ygap(-1))
 +
 crr*rlag(-1) ;
[name = 'Observed interest rate',relax='zlb']
 r = rnot + ms;
[name = 'Observed interest rate',bind='zlb']
 r = rlb-conster + inomobszlb*ms; //-> and remove inom from obs
[name = 'Auxiliary notional interest rate',bind='zlb']
rlag = rnot;
[name = 'Auxiliary notional interest rate',relax='zlb']
rlag = r;
 [name='Output gap check']
 ygap = cfc*(calfa*(zcap)+(1-calfa)*lab);
[name='Law of motion for productivity']
a = crhoa*a(-1) + ea;
[name='Law of motion for risk premium']
b = crhob*b(-1) + eb;
[name='Law of motion for spending process']
g = crhog*(g(-1)) + eg + cgy*ea;
[name='Law of motion for investment specific technology shock process']
qs = crhoqs*qs(-1) + eqs;
[name='Law of motion for monetary policy shock process']
ms = em;
[name='Law of motion for price markup shock process']
spinf = epinf;
epinfma=epinf;
[name='Law of motion for wage markup shock process']
sw = ew;
ewma=ew;
[name='Law of motion for capital, SW Equation (8) (see header notes)']
kp = (1-cikbar)*kp(-1)+cikbar*inve + cikbar*cgamma^2*csadjcost*qs ;
[name='Observation equation output']
fsh = 0.8*fsh(-1) + es;
spread = -fspr*nw + fsh + 0.001*nw^2;
nw = fnw*nw(-1) + fq*pk*0.2 - 0.4*spread + en;
credit = fcr*credit(-1) + 0.1*y + 0.05*nw - 0.3*spread + ec;
tprem = ftp*tprem(-1) + 0.15*spread + 0.05*(r - pinf);
fcond = 0.6*spread + 0.2*tprem;
dcredit = credit - credit(-1) + ctrend;
dy=y-y(-1)+ctrend;
[name='Observation equation consumption']
dc=c-c(-1)+ctrend;
[name='Observation equation investment']
dinve=inve-inve(-1)+ctrend;
[name='Observation equation real wage']
dw=w-w(-1)+ctrend;
[name='Observation equation inflation']
pinfobs = 1*(pinf) + constepinf;
[name='Observation equation interest rate']
robs = 1*(r) + conster;
[name='Observation equation hours worked']
labobs = lab + constelab;
end;
occbin_constraints;
name 'zlb'; bind rnot+conster<=rlb; //relax rnot+conster> rlb;
end;
steady_state_model;
dcredit=ctrend;
dy=ctrend;
dc=ctrend;
dinve=ctrend;
dw=ctrend;
pinfobs = constepinf;
robs = (((1+constepinf/100)/((1/(1+constebeta/100))*(1+ctrend/100)^(-csigma)))-1)*100;
labobs = constelab;
cpie=1+constepinf/100; %gross inflation rate
cgamma=1+ctrend/100 ; %gross growth rate
cbeta=1/(1+constebeta/100); %discount factor
clandap=cfc; %fixed cost share/gross price markup
cbetabar=cbeta*cgamma^(-csigma); %growth-adjusted discount factor in Euler equation
cr=cpie/(cbeta*cgamma^(-csigma)); %steady state gross real interest rate
crk=(cbeta^(-1))*(cgamma^csigma) - (1-ctou); %R^k_{*}: steady state rental rate
cw = (calfa^calfa*(1-calfa)^(1-calfa)/(clandap*crk^calfa))^(1/(1-calfa)); %steady state real wage
cikbar=(1-(1-ctou)/cgamma); %(1-k_1) in equation LOM capital, equation (8)
cik=(1-(1-ctou)/cgamma)*cgamma; %i_k: investment-capital ratio
clk=((1-calfa)/calfa)*(crk/cw); %labor to capital ratio
cky=cfc*(clk)^(calfa-1); %k_y: steady state output ratio
ciy=cik*cky; %investment-output ratio
ccy=1-cg-cik*cky; %consumption-output ratio
crkky=crk*cky; %z_y=R_{*}^k*k_y
cwhlc=(1/clandaw)*(1-calfa)/calfa*crk*cky/ccy; %W^{h}_{*}*L_{*}/C_{*} used in c_2 in equation (2)
cwly=1-crk*cky; %unused parameter
conster=(cr-1)*100; %steady state federal funds rate ($\bar r$)
end;
varobs dy dc dinve labobs pinfobs dw robs spread dcredit tprem;
shocks;
var dy; stderr 0.177022;
var dc; stderr 0.173481;
var dinve; stderr 0.327036;
var labobs; stderr 0.370093;
var pinfobs; stderr 0.0303514;
var dw; stderr 0.0427572;
var robs; stderr 0.0560402;
var spread; stderr 0.0229513;
var dcredit; stderr 0.0694499;
var tprem; stderr 0.0153071;
end;
estimated_params; crpi, normal_pdf, 1.488, 0.1; cry, normal_pdf, 0.0593, 0.02; fspr, normal_pdf, 0.05, 0.01; end;
