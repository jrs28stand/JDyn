# Does a Julia process end after it has used the k-order library? usage: julia --project=. tools/ci/exit_check.jl MODE
mode = ARGS[1]
mode == "blas1" && (ENV["OPENBLAS_NUM_THREADS"] = "1")
mode == "omp1" && (ENV["OMP_NUM_THREADS"] = "1")
using JDyn, Libdl
const JC = JDyn.JDynCore
if mode != "none"
    path = JC.korder_library()
    if mode != "load"
        mktempdir() do d
            write(joinpath(d, "m.mod"), """
var c k a; varexo e u; parameters al be de rh; al=0.33; be=0.99; de=0.025; rh=0.9;
model; c^(-2)=be*c(+1)^(-2)*(al*exp(a(+1))*k^(al-1)+1-de); k=exp(a)*k(-1)^al-c+(1-de)*k(-1)+u; a=rh*a(-1)+e; end;
steady_state_model; a=0; k=((1/be-1+de)/al)^(1/(al-1)); c=k^al-de*k; end; steady;
shocks; var e; stderr 0.02; var u; stderr 0.05; end;
stoch_simul(order=4,irf=0,noprint);
""")
            redirect_stdout(() -> JDyn.dynare(joinpath(d, "m.mod"); plots=false), devnull)
        end
    end
    println(filter(contains(r"blas|korder"i), dllist()))
    mode == "close" && (Libdl.dlclose(JC._korder_lib[]); JC._korder_lib[] = C_NULL)
    mode == "terminate" && atexit(() -> (flush(stdout); flush(stderr); ccall((:TerminateProcess, "kernel32"), stdcall, Int32, (Ptr{Cvoid}, UInt32), ccall((:GetCurrentProcess, "kernel32"), stdcall, Ptr{Cvoid}, ()), 0)))
end
println("last line: $mode"); flush(stdout)
