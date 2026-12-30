# When full garbage collections run (JDynCore/src/gc_policy.jl): not before the memory in use has grown by the set amount
using JDyn, Test

@testset "full garbage collections wait for growth" begin
    switched() = ccall(:jl_gc_auto_full_collection_is_enabled, Cint, ()) == 0
    fulls() = Base.gc_num().full_sweep
    if JDyn._GC_SWITCH[] == C_NULL
        @test JDyn.set_full_gc_growth!(100) === nothing          # a Julia without the switch: nothing happens
    else
        old = JDyn._GC_GROWTH[] ÷ 10^6
        keep = Any[]
        try
            JDyn.set_full_gc_growth!(400)
            GC.gc(true)
            n = fulls()
            for _ in 1:40; keep = [rand(10^5) for _ in 1:10]; GC.gc(false); end           # 320 MB of garbage, little of it alive
            @test fulls() == n && switched()
            for _ in 1:60; push!(keep, zeros(10^6)); keep[end][1] = 1.0; end               # 480 MB kept: the next ones may be full
            for _ in 1:3; GC.gc(false); end
            @test !switched() || fulls() > n
            empty!(keep); GC.gc(true); GC.gc(false)
            @test switched()                                                                # the account starts again after a full one
            JDyn.set_full_gc_growth!(0)
            @test !switched()
        finally
            empty!(keep); JDyn.set_full_gc_growth!(old)
        end
    end
    @test GC.enable(true)                                         # on after loading (JDynStart)
end

@testset "a session with --heap-size-hint is told once" begin
    C = JDyn.JDynCore
    said = C._HINT_SAID[]
    C._HINT_SAID[] = false
    if Base.JLOptions().heap_size_hint > 0
        @test_logs (:warn, r"--heap-size-hint") C._heap_hint_notice()
    else
        @test_logs C._heap_hint_notice()
    end
    @test C._HINT_SAID[]
    C._HINT_SAID[] = said
end
