# Differential harness for the compiled MATLAB path (src/matlab/compile.jl): the interpreter and the compiled closures must agree bit for bit.
# `diff_steadystate(modfile; nperturb)` loads the model, runs its `_steadystate.m` with the model's parameters and perturbed ones, interpreted and
# compiled (threshold 1), in the default mode and in Octave mode, and compares ys, params and errors with `_beq` (===, NaN-aware).
const _C = JDyn.JDynCore

function _lcg_uniforms(n, seed)
    x = UInt64(seed); out = Float64[]
    for _ in 1:n
        x = x * 6364136223846793005 + 1442695040888963407
        push!(out, Float64(x >> 11) / 2.0^53)
    end
    out
end

function _run_ss(m, f, params, exo)
    try
        (f(m, copy(params), copy(exo)), "")
    catch e
        (nothing, e isa _C.SteadyStateError ? "SteadyStateError: " * e.msg : e isa _C.MatlabError ? "MatlabError: " * e.msg : sprint(showerror, e))
    end
end

"Returns (ncases, nmismatch, report::NamedTuple) for the model file."
function diff_steadystate(modfile::AbstractString; nperturb::Int=12, modes=(false, true))
    m = _C.load(modfile)
    f = _C.steady_state_file_fn(m)
    f === nothing && return (0, 0, nothing)
    base = copy(m.params); exo = zeros(m.n_exo)
    cases = Vector{Float64}[copy(base)]
    u = _lcg_uniforms(nperturb * length(base), 12345)
    for k in 1:nperturb
        p = copy(base)
        for i in eachindex(p)
            isfinite(p[i]) && (p[i] *= 1 + 0.04 * (u[(k-1)*length(base)+i] - 0.5))
        end
        push!(cases, p)
    end
    p = copy(base); p[1] = -abs(p[1]) - 1.0; push!(cases, p)        # a parameter outside the domain
    ncase = nmis = 0
    mism = String[]
    old_on = _C.COMPILE_ON[]; old_th = _C.COMPILE_THRESHOLD[]; old_oct = _C.octave_exact(); old_ver = _C.VERIFY[]
    try
        _C.VERIFY[] = false
        for oct in modes
            _C.set_octave_exact!(oct)
            ref = [begin _C.COMPILE_ON[] = false; _run_ss(m, f, p, exo) end for p in cases]
            _C.clear_compiled_matlab!(); _C.COMPILE_ON[] = true; _C.COMPILE_THRESHOLD[] = 1
            got = [_run_ss(m, f, p, exo) for p in cases]
            got2 = [_run_ss(m, f, p, exo) for p in cases]          # second pass: everything compiled by now
            for (i, (a, b, b2)) in enumerate(zip(ref, got, got2))
                ncase += 2
                for (tag, x) in (("first", b), ("second", b2))
                    ok = a[2] == x[2] && _C._beq(a[1], x[1])
                    ok || (nmis += 1; push!(mism, "oct=$oct case $i ($tag pass): $(a[2]) | $(x[2])"))
                end
            end
        end
    finally
        _C.COMPILE_ON[] = old_on; _C.COMPILE_THRESHOLD[] = old_th; _C.set_octave_exact!(old_oct); _C.VERIFY[] = old_ver
    end
    (ncase, nmis, (report=_C.compile_report(), mismatches=mism))
end
