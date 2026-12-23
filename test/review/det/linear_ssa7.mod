var y p r a; varexo e; parameters be si ka fp ra; be=0.99; si=1.5; ka=0.1; fp=1.8; ra=0.8;
model(linear); y=0.3*y(-1)+0.7*y(+1)-1/si*(r-p(+1))+a; p=be*p(+1)+ka*y; r=0.5*r(-1)+0.5*fp*p; a=ra*a(-1)+e; end;
shocks; var e; periods 1; values 0.1; end;
perfect_foresight_setup(periods=30);
perfect_foresight_solver(stack_solve_algo=7,tolf=1e-2);
