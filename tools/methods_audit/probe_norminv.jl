# Methods audit probe (no JDyn loaded): the MATLAB interpreter's norminv (sqrt(2)*erfinv(2p-1)) against the statistics package's
# formula (-sqrt(2)*erfcinv(2p); SpecialFunctions' erfcinv stands in for Octave's lo-specfun erfcinv here).
# Run: julia --project=<env with SpecialFunctions> tools/methods_audit/probe_norminv.jl
using SpecialFunctions
for p in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 0.01, 0.05, 0.3, 0.5, 0.9, 0.99, 1 - 1e-6)
    a = sqrt(2.0) * erfinv(2p - 1)
    b = -sqrt(2.0) * erfcinv(2p)
    println(rpad(p, 10), "  interp: ", rpad(a, 24), " stats-form: ", rpad(b, 24), " rel diff: ", abs(a - b) / abs(b))
end
