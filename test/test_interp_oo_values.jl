# MATLAB value semantics of oo_ in the .mod file's MATLAB lines: whatever is read out of oo_ (the whole struct, a sub-struct, a cell,
# a matrix) is a value of its own, so a later write to the copy never changes oo_, nor a write to oo_ the copy.  The interpreter reads
# chains like oo_.a.b.(c)(k) by reference and copies only what escapes (src/matlab/interp.jl, `_ev_borrow`); these cases check that
# nothing aliases.
using Test, JDyn, Logging

# the helper functions of the .mod file, each in its own .m file (the preprocessor takes no functions in a .mod file)
const OOV_FUNCS = Dict(
    "mustbe" => """
function mustbe(c, what)
  if ~c
    error(what)
  end
end
""",
    "change_arg" => """
function z = change_arg(z)
  z.x(1) = -100;
  z.s.t.u(1) = -100;
end
""",
    "set_third" => """
function set_third()
  global oo_
  oo_.my.x(3) = 33;
  oo_.my.s.t.u(2) = 34;
end
""",
    "write_then_one" => """
function i = write_then_one()
  global oo_
  oo_.my.x(1) = 1000;
  i = 1;
end
""",
)

const OOV_MOD = """
var y k; varexo e; parameters rho alpha;
rho = 0.9; alpha = 0.3;
model;
y = rho*y(-1) + e;
k = alpha*k(-1) + y;
end;
shocks; var e; stderr 1; end;
stoch_simul(order=1, irf=0, nograph, noprint);


% the whole struct
a = oo_;
a.dr.ys(1) = 99;
mustbe(oo_.dr.ys(1) == 0, 'write to a copy of oo_ changed oo_');
oo_.dr.ys(2) = 5;
mustbe(a.dr.ys(2) == 0, 'write to oo_ changed a copy of oo_');

% sub-structs, matrices, nested
oo_.my.x = [1 2 3];
b = oo_.my;
b.x(2) = 7;
mustbe(oo_.my.x(2) == 2, 'sub-struct copy: oo_ changed');
c = oo_.my.x;
oo_.my.x(2) = 5;
mustbe(c(2) == 2, 'matrix read from oo_ changed with oo_');
mustbe(b.x(2) == 7 && b.x(1) == 1, 'sub-struct copy changed with oo_');
c(3) = 30;
mustbe(oo_.my.x(3) == 3, 'write to a matrix read from oo_ changed oo_');
oo_.my.s.t.u = [1 2];
t = oo_.my.s.t;
oo_.my.s.t.u(1) = 10;
mustbe(t.u(1) == 1, 'nested struct copy changed with oo_');
f = oo_.my.s;
f.t.u(2) = 20;
mustbe(oo_.my.s.t.u(2) == 2, 'write to a nested copy changed oo_');
nm = 't';
g = oo_.my.s.(nm).u;
g(1) = -1;
mustbe(oo_.my.s.(nm).u(1) == 10, 'dynamic field read aliases oo_');
w = oo_.my.s.t.u(:);
w(1) = -5;
mustbe(oo_.my.s.t.u(1) == 10, 'colon read aliases oo_');
m = oo_.dr.ghx;
m(1,1) = 100;
mustbe(oo_.dr.ghx(1,1) ~= 100, 'ghx read aliases oo_');
mustbe(oo_.dr.ghx(1,1) == 0.9, 'indexed read');

% cells
oo_.my.c = {1, {2, [3 4]}};
d = oo_.my.c;
d{2}{2} = 0;
mustbe(isequal(oo_.my.c{2}{2}, [3 4]), 'write to a cell copy changed oo_');
oo_.my.c{1} = 8;
mustbe(d{1} == 1, 'cell copy changed with oo_');
e2 = oo_.my.c(2);
e2{1}{1} = -2;
mustbe(oo_.my.c{2}{1} == 2, 'cell slice aliases oo_');
h = oo_.my.c{2};
h{1} = -3;
mustbe(oo_.my.c{2}{1} == 2, 'brace read aliases oo_');

% a struct field holding a cell, read by chain
oo_.my.n.list = {[1 1]};
q = oo_.my.n.list;
q{1}(1) = 4;
mustbe(oo_.my.n.list{1}(1) == 1, 'cell read by chain aliases oo_');

% function arguments
r = change_arg(oo_.my);
mustbe(oo_.my.x(1) == 1 && oo_.my.s.t.u(1) == 10, 'function argument aliases oo_');
mustbe(r.x(1) == -100, 'function result');

% anonymous functions capture by value
x = oo_.my.x;
fh = @() x;
gh = @() oo_.my.x;
oo_.my.x(1) = 42;
y1 = fh();
y2 = gh();
mustbe(y1(1) == 1 && y2(1) == 1, 'captured value changed with oo_');

% a global write inside a function
k1 = oo_.my.x;
k2 = oo_.my.s;
set_third();
mustbe(k1(3) == 3 && k2.t.u(2) == 2, 'value held across a global write changed');
mustbe(oo_.my.x(3) == 33 && oo_.my.s.t.u(2) == 34, 'global write lost');

% an index expression that writes oo_ while it is evaluated: the value being indexed is the one read before
before = oo_.my.x(1);
v = oo_.my.x(write_then_one());
mustbe(v == before && oo_.my.x(1) == 1000, 'index expression with a write');

% save / load
z = oo_.my;
save('oov_saved', 'z');
S = load('oov_saved');
S.z.x(1) = -7;
mustbe(oo_.my.x(1) == 1000, 'loaded copy aliases oo_');

% values held across a Dynare command
held_dr = oo_.dr;
held_ghx = oo_.dr.ghx;
M_.params(1) = 0.5;
stoch_simul(order=1, irf=0, nograph, noprint) y k;
mustbe(oo_.dr.ghx(1,1) == 0.5, 'second solution');
mustbe(held_dr.ghx(1,1) == 0.9 && held_ghx(1,1) == 0.9, 'value held across stoch_simul changed');
reached_end = 1;
"""

@testset "interpreter: values read from oo_ are copies" begin
    d = mktempdir()
    write(joinpath(d, "oov.mod"), OOV_MOD)
    for (name, text) in OOV_FUNCS
        write(joinpath(d, "$name.m"), text)
    end
    ws = with_logger(NullLogger()) do
        redirect_stdout(devnull) do
            JDyn.dynare(joinpath(d, "oov.mod"))
        end
    end
    @test vec(ws.oo_.my.x) == [1000.0, 5.0, 33.0]
    @test vec(ws.oo_.my.s.t.u) == [10.0, 34.0]
    @test ws.oo_.dr.ghx[1, 1] == 0.5
end
