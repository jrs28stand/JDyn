# The in-process cache of compiled generated code (src/model.jl, "in-process cache of compiled generated code"): a second load of the same
# generated text reuses the module (no new compile), an edited model or another mode misses, the size is a number (0 = off, n = LRU of n
# models), release!() empties it, and results are bit for bit those of an uncached run.
using Test, JDyn, Logging

const MC_MOD = """
var y c k i h a;
varexo e;
parameters beta delta alpha rho sigma theta;
alpha = 0.36; beta = 0.99; delta = 0.025; rho = 0.95; sigma = 0.01; theta = 2.95;
model;
c*theta*h^(1+0.5) = (1-alpha)*y;
k = beta*(((exp(a)*c)/(exp(a(+1))*c(+1)))*(exp(a(+1))*alpha*y(+1)+(1-delta)*k));
y = exp(a)*(k(-1)^alpha)*(h^(1-alpha));
k = exp(a)*(y-c)+(1-delta)*k(-1);
i = k - (1-delta)*k(-1);
a = rho*a(-1)+e;
end;
initval;
y = 1.08; c = 0.80; h = 0.29; k = 11.08; i = 0.28; a = 0; e = 0;
end;
shocks; var e = sigma^2; end;
steady;
stoch_simul(order=2, irf=10, periods=200, nograph);
"""

function mc_run(src; name="mcache", oct=false)
    d = mktempdir()
    write(joinpath(d, "$name.mod"), src)
    prev = JDyn.set_octave_exact!(oct)
    try
        with_logger(NullLogger()) do
            JDyn.dynare(joinpath(d, "$name.mod"))
        end
    finally
        JDyn.set_octave_exact!(prev)
    end
end
mc_bits(ws) = [reinterpret(UInt64, vec(Float64.(x))) for x in (ws.oo_.dr.ghx, ws.oo_.dr.ghu, ws.oo_.dr.ghxx, ws.oo_.dr.ghuu, ws.oo_.dr.ghs2,
                                                                ws.oo_.endo_simul, ws.oo_.steady_state, ws.oo_.irfs.y_e)]
mc_mod(ws) = ws.model.fns.mod

@testset "model cache" begin
    prev = JDyn.set_model_cache_size!(32)
    try
        JDyn.clear_model_cache!()
        @test JDyn.model_cache_info().size == 32
        # cache off: the reference results, a new module per load
        JDyn.set_model_cache_size!(0)
        w0 = mc_run(MC_MOD); w0b = mc_run(MC_MOD)
        @test mc_mod(w0) !== mc_mod(w0b)
        @test JDyn.model_cache_info().models == 0
        # default size: the second load of the same text is a hit (same module), results bit for bit as without the cache
        JDyn.set_model_cache_size!(32)
        w1 = mc_run(MC_MOD)
        i1 = JDyn.model_cache_info()
        w2 = mc_run(MC_MOD)
        i2 = JDyn.model_cache_info()
        @test i2.hits == i1.hits + 1 && i2.misses == i1.misses
        @test mc_mod(w1) === mc_mod(w2)
        @test mc_bits(w1) == mc_bits(w0) && mc_bits(w2) == mc_bits(w0)
        # an edited model misses (a parameter value only: the generated code is the same text, so that one hits; an equation edit misses)
        w3 = mc_run(replace(MC_MOD, "rho = 0.95" => "rho = 0.9"))
        @test mc_mod(w3) === mc_mod(w1)
        @test w3.oo_.dr.ghx != w1.oo_.dr.ghx                       # parameters are per run, never cached
        w4 = mc_run(replace(MC_MOD, "i = k - (1-delta)*k(-1);" => "i = k - (1-delta)*k(-1) + 0.001*a;"))
        @test mc_mod(w4) !== mc_mod(w1)
        @test JDyn.model_cache_info().models == 2
        # Octave mode is cached apart (its module also holds the translated MATLAB functions), and agrees with an uncached Octave-mode run
        if JDyn.JDynCore.ref_available()
            o1 = mc_run(MC_MOD; oct=true)
            @test mc_mod(o1) !== mc_mod(w1)
            o2 = mc_run(MC_MOD; oct=true)
            @test mc_mod(o2) === mc_mod(o1)
            JDyn.set_model_cache_size!(0)
            o0 = mc_run(MC_MOD; oct=true)
            JDyn.set_model_cache_size!(32)
            @test mc_bits(o1) == mc_bits(o0) && mc_bits(o2) == mc_bits(o0)
        end
        # size 1: a second model evicts the first
        JDyn.clear_model_cache!()
        JDyn.set_model_cache_size!(1)
        a1 = mc_run(MC_MOD); b1 = mc_run(replace(MC_MOD, "i = k - (1-delta)*k(-1);" => "i = k - (1-delta)*k(-1) + 0.001*a;"))
        @test JDyn.model_cache_info().models == 1
        a2 = mc_run(MC_MOD)
        @test mc_mod(a2) !== mc_mod(a1)
        @test mc_bits(a2) == mc_bits(w0)
        # a smaller size evicts down to it at once
        JDyn.set_model_cache_size!(32); mc_run(replace(MC_MOD, "i = k - (1-delta)*k(-1);" => "i = k - (1-delta)*k(-1) + 0.001*a;"))
        @test JDyn.model_cache_info().models == 2
        JDyn.set_model_cache_size!(1)
        @test JDyn.model_cache_info().models == 1
        @test_throws ArgumentError JDyn.set_model_cache_size!(-1)
        # a MATLAB function file next to the .mod that the steady_state_model block calls is a run-time object, not part of the cached
        # code: an edit of the file is seen by the next run
        JDyn.set_model_cache_size!(32)
        dh = mktempdir()
        write(joinpath(dh, "mchelp.mod"), """
            var y; varexo e; parameters rho mu;
            rho = 0.5; mu = 2;
            model; y = mu*(1-rho) + rho*y(-1) + e; end;
            steady_state_model; y = mchelper(mu); end;
            shocks; var e = 0.01; end;
            steady(nocheck);
            """)
        write(joinpath(dh, "mchelper.m"), "function v = mchelper(m)\nv = m;\nend\n")
        hrun() = with_logger(NullLogger()) do; JDyn.dynare(joinpath(dh, "mchelp.mod")); end
        h1 = hrun()
        write(joinpath(dh, "mchelper.m"), "function v = mchelper(m)\nv = m + 1;\nend\n")
        h2 = hrun()
        @test vec(h1.oo_.steady_state) == [2.0]
        @test vec(h2.oo_.steady_state) == [3.0]
        # release!() empties it
        JDyn.set_model_cache_size!(32); mc_run(MC_MOD)
        @test JDyn.model_cache_info().models >= 1
        JDyn.release!()
        @test JDyn.model_cache_info().models == 0
        r1 = mc_run(MC_MOD)
        @test mc_mod(r1) !== mc_mod(a2)
    finally
        JDyn.set_model_cache_size!(prev)
        JDyn.clear_model_cache!()
    end
end
