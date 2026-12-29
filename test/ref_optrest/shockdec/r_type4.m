addpath /root/ref/dynare-7.2/matlab/utilities/dataset
load c4.mat      % r0.mod with q2a entry 4 of r0pr.m: Cr = real(P.c4)
y=[0.5 -2.0 0.3 0.2 1.0 1.5 0.2 1.0 -1.7 -1.2 -3.0 0.4 0.1 0.2 0.3 -2.5]'; p=[1 2 1 3 2 1 2 2 1 1 2 1 1 3 1 2]'/10;
[ya,yass,gya,gyass]=quarterly2annual(y,1,0.01,4,0,0);
aux.y=p; aux.yss=2; aux.type=[4 1]; aux.islog=0; aux.GYTREND0=0.002;
[ya8,yass8,gya8,gyass8]=quarterly2annual(y,1,0.01,8,0,aux);
R=struct('c4',Cr,'y',y,'p',p,'ya_re',real(ya),'ya_im',imag(ya),'yass',yass,'gya_re',real(gya),'gya_im',imag(gya),'gyass',gyass,'ya8_re',real(ya8),'ya8_im',imag(ya8),'yass8',yass8,'gya8_re',real(gya8),'gya8_im',imag(gya8),'gyass8',gyass8);
save('-v7','type4.mat','-struct','R');
