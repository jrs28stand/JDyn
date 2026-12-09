# Compiled MATLAB (src/matlab/compile.jl): bit-identity with the interpreter, per-node fallback, cache behaviour, the switch.
using Test, JDyn
const C = JDyn.JDynCore

const _FUNCS = Dict(
"f_arith.m" => """
function [a, b, c] = f_arith(x, y)
  a = x.^2 + y.*3 - exp(x)/2;
  b = x^2 - sqrt(abs(y)) + log(abs(x) + 1);
  v = [1 2 3; 4 5 6];
  c = v(2, end) + v(end) * x - sum(v(:)) + max([x y 2]);
  c = c + (x > y) * 2 + ~(x < y) + (x == y);
end
""",
"f_loops.m" => """
function [s, n, k] = f_loops(m)
  s = 0; n = 0; k = 0;
  for i = 1:m
    if mod(i, 2) == 0
      continue
    elseif i > 15
      break
    else
      s = s + i^2 / (1 + i);
    end
    n = n + 1;
  end
  while s > 3 && k < 50
    s = s / 1.7; k = k + 1;
  end
  x = zeros(1, 4);
  for j = 1:4, x(j) = j^2; end
  s = s + sum(x);
  for q = [1.5 2.5; 3.5 4.5]
    n = n + sum(q);
  end
  switch k
    case {1, 2}
      n = n + 100;
    case 3
      n = n + 7;
    otherwise
      n = n - 1;
  end
end
""",
"f_misc.m" => """
function [r, t, msg] = f_misc(a, varargin)
  if nargin < 1, a = 2; end
  r = helper_sq(a) + numel(varargin);
  g = @(z) z.^2 + a;
  h = @(u, w) g(u) * w;
  t = h(3, 2) + fzero(@(z) z^3 - a - 5, 1.5);
  s.f = 3; s.g = [1 2 3]; s.f = s.f + s.g(2);
  c = {1, 'abc', [4 5 6]};
  r = r + s.f + c{3}(2) + numel(c{2});
  str = ['id', int2str(a), '_x'];
  msg = '';
  try
    q = zeros(2, 2); q(3, 3, 3);
    r = r + undefined_name_zz;
  catch err
    msg = [str ':' err.message];
  end
  w = ~isempty(varargin) && varargin{1} > 0 || a < 0;
  r = r + w;
end
function y = helper_sq(x)
  y = x * x;
  if y > 100, y = 100; return; end
  y = y + 1;
end
""",
"f_err.m" => """
function r = f_err(x)
  v = [1 2 3];
  r = v(x) + 1;
end
""",
"f_sub.m" => """
function r = f_sub(x)
  r = 2 * x;
end
""",
"f_call.m" => """
function r = f_call(n)
  r = 0;
  for i = 1:n
    r = r + f_sub(i) + abs(-i) + length([1 2 3]);
  end
  [mx, ix] = max([3 9 4]);
  r = r + mx * 10 + ix;
end
""")

function _setup_dir()
    d = mktempdir()
    for (n, t) in _FUNCS
        write(joinpath(d, n), t)
    end
    d
end

_beq = C._beq
function _call(d, name, args, nout)
    I = C.Interp(d)
    try
        r = C.mcall(I, name, Any[a for a in args], nout, I.base)
        (r, "", I.steps)
    catch e
        (nothing, e isa C.MatlabError ? "MatlabError: " * e.msg : e isa C.Unsupported ? "Unsupported: " * e.msg : sprint(showerror, e), I.steps)
    end
end

@testset "compiled MATLAB == interpreter (bit for bit)" begin
    d = _setup_dir()
    cases = [("f_arith", [1.3, 0.7], 3), ("f_arith", [-2.1, 5.5], 3), ("f_arith", [0.0, -0.0], 3), ("f_arith", [NaN, 1.0], 3), ("f_arith", [Inf, 2.0], 3),
             ("f_loops", [7.0], 3), ("f_loops", [30.0], 3), ("f_loops", [0.0], 3),
             ("f_misc", [2.0], 3), ("f_misc", [-3.0, 4.0], 3), ("f_misc", [5.0, 1.0, 2.0], 3),
             ("f_err", [2.0], 1), ("f_err", [9.0], 1), ("f_err", [0.5], 1),
             ("f_call", [6.0], 1), ("f_call", [0.0], 1)]
    old_on, old_th, old_oct, old_ver = C.COMPILE_ON[], C.COMPILE_THRESHOLD[], C.octave_exact(), C.VERIFY[]
    try
        for oct in (false, true), (name, args, nout) in cases
            C.set_octave_exact!(oct)
            C.VERIFY[] = false
            C.COMPILE_ON[] = false
            ref = _call(d, name, args, nout)
            C.clear_compiled_matlab!(); C.COMPILE_ON[] = true; C.COMPILE_THRESHOLD[] = 1
            got1 = _call(d, name, args, nout)
            got2 = _call(d, name, args, nout)        # the compiled closures this time
            for got in (got1, got2)
                @test ref[2] == got[2]
                @test _beq(ref[1], got[1])
                @test ref[3] == got[3]               # the same number of interpreter steps (tick parity)
            end
        end
        # verify mode: every compiled call is also interpreted and compared
        C.COMPILE_ON[] = true; C.COMPILE_THRESHOLD[] = 1; C.clear_compiled_matlab!(); C.VERIFY[] = true
        empty!(C.VERIFY_LOG); C.VERIFY_COUNT[] = 0
        for (name, args, nout) in cases
            _call(d, name, args, nout); _call(d, name, args, nout)
        end
        @test C.VERIFY_COUNT[] == 0
        # the compiler really compiled things and left only the stated node kinds to the interpreter
        rep = C.compile_report()
        @test rep.compiled > 5
        @test rep.failed == 0
        @test rep.native_nodes > 3 * rep.fallback_nodes
    finally
        C.COMPILE_ON[] = old_on; C.COMPILE_THRESHOLD[] = old_th; C.set_octave_exact!(old_oct); C.VERIFY[] = old_ver
        C.clear_compiled_matlab!()
    end
end

@testset "threshold, switch, cache invalidation" begin
    d = _setup_dir()
    old_on, old_th = C.COMPILE_ON[], C.COMPILE_THRESHOLD[]
    try
        C.COMPILE_ON[] = true; C.COMPILE_THRESHOLD[] = 3; C.clear_compiled_matlab!()
        for _ in 1:2; _call(d, "f_sub", [2.0], 1); end
        @test isempty(filter(kv -> kv[2].fn !== nothing, collect(C._CBODY)))           # two calls: still interpreted
        _call(d, "f_sub", [2.0], 1)
        @test any(kv -> kv[2].fn isa Function, collect(C._CBODY))                       # the third compiles it
        # an edited file is parsed again: the old closure is not used
        write(joinpath(d, "f_sub.m"), "function r = f_sub(x)\n  r = 3 * x;\nend\n")
        @test _call(d, "f_sub", [2.0], 1)[1][1] == 6.0
        write(joinpath(d, "f_sub.m"), "function r = f_sub(x)\n  r = 4 * x;\nend\n")
        for _ in 1:5; @test _call(d, "f_sub", [2.0], 1)[1][1] == 8.0; end
        # the switch
        C.clear_compiled_matlab!(); C.COMPILE_ON[] = false
        for _ in 1:5; _call(d, "f_sub", [2.0], 1); end
        @test isempty(C._CBODY) && isempty(C._UNIT_CACHE)
        # release!() empties the caches
        C.COMPILE_ON[] = true
        for _ in 1:5; _call(d, "f_sub", [2.0], 1); end
        @test !isempty(C._CBODY)
        C.clear_caches!()
        @test isempty(C._CBODY) && isempty(C._UNIT_CACHE)
    finally
        C.COMPILE_ON[] = old_on; C.COMPILE_THRESHOLD[] = old_th; C.clear_compiled_matlab!()
    end
end

@testset "unsupported statements fall back per node" begin
    d = mktempdir()
    write(joinpath(d, "g_fb.m"), """
function r = g_fb(x)
  global M_
  r = x + 1;
  persistent_free = 2;
  eval('r = r * 3;');
  r = r + persistent_free;
end
""")
    old_on, old_th = C.COMPILE_ON[], C.COMPILE_THRESHOLD[]
    try
        C.COMPILE_ON[] = false
        ref = _call(d, "g_fb", [1.0], 1)
        C.COMPILE_ON[] = true; C.COMPILE_THRESHOLD[] = 1; C.clear_compiled_matlab!()
        for _ in 1:3
            got = _call(d, "g_fb", [1.0], 1)
            @test ref[2] == got[2] && _beq(ref[1], got[1]) && ref[3] == got[3]
        end
    finally
        C.COMPILE_ON[] = old_on; C.COMPILE_THRESHOLD[] = old_th; C.clear_compiled_matlab!()
    end
end

@testset "steady-state files: interpreter == compiled" begin
    include(p) = Base.include(@__MODULE__, abspath(p))
    include(joinpath(@__DIR__, "compile_harness.jl"))
    ex = joinpath(get(ENV, "DYNARE_SRC", "/root/ref/dynare-7.2"), "examples")
    mods = [joinpath(ex, "stochastic_simulations", "nk_baseline.mod"), joinpath(ex, "optimal_policy", "nk_ramsey_steady_file.mod"),
            joinpath(get(ENV, "DYNARE_SRC", "/root/ref/dynare-7.2"), "tests", "steady_state", "walsh1_old_ss.mod"),
            joinpath(get(ENV, "DYNARE_SRC", "/root/ref/dynare-7.2"), "tests", "expectations", "expectation_ss_old.mod")]
    for mod in mods
        isfile(mod) || continue
        dir = mktempdir()
        for f in readdir(dirname(mod))
            (startswith(f, splitext(basename(mod))[1]) || f in ("rbcii-calibration.inc",)) && cp(joinpath(dirname(mod), f), joinpath(dir, f))
        end
        n, nmis, rep = diff_steadystate(joinpath(dir, basename(mod)); nperturb=4)
        @test n > 0
        @test nmis == 0
    end
end
