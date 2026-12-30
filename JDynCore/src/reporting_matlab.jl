# `report(...)` and `create_sur_report` in the MATLAB lines of a .mod file (src/reporting.jl): the report object the interpreter
# sees. It is a handle, as in Dynare: `r.addPage()` and `r = r.addPage()` are the same, `write(r)` is `r.write()`.
# Relative paths start at the .mod file's folder; files are written where Dynare writes them. The one program run is a TeX
# compiler (pdflatex, lualatex or xelatex), with shell escape off.

struct MReport <: MObject
    r::DynareReport
end
mclass(::MReport) = "report"
shape_of(::MReport) = (1, 1)
_isprop(::MReport, name) = false

_mreport_files(I) = RFiles(I.dir === nothing ? pwd() : String(I.dir), true)
"A report of the .mod file's lines, with the run's replicate_dynare_bugs and colours."
function _mreport(I, a)
    m = I.host === nothing ? nothing : I.host.model
    m isa Model || return _rnew(a, (), _mreport_files(I))
    _rnew(a, (), _mreport_files(I); replicate=_model_replicate_bugs(m), scheme=palette_scheme(m))
end

function _register_reporting!()
    OBJM["report"] = Dict{String,Function}()
    OBJDOT["report"] = Set{String}()
    for name in _RMETHODS
        dm!("report", String(name)) do I, a, nout
            o = a[1]
            o isa MReport || merr("$name: the first argument must be a report")
            name in (:write, :compile) && _need_exec("report.$name")
            out = _rcall(o.r, name, Any[a[2:end]...], Pair{Symbol,Any}[])
            Any[name === :numPages ? Float64(out) : o]
        end
    end
    bi!("report") do I, a, nout
        length(a) == 1 && a[1] isa MReport && return a[1]
        MReport(_mreport(I, a))
    end
    bi!("create_sur_report") do I, a, nout
        length(a) <= 2 || merr("Invalid call to create_sur_report")
        oo = I.globals["oo_"]
        res = oo isa MStruct ? get(oo, "sur", nothing) : has_field(oo, "sur") ? get_field(oo, "sur") : nothing
        if !(res isa MStruct) || isempty(keys(res))
            _console("create_sur_report: to use this function you must have already estimated a SUR model\n")
            return Any[]
        end
        rep = isempty(a) ? _mreport(I, Any[]) : a[1] isa MReport ? a[1].r : merr("the first argument must be a report")
        _rsur_report(res, rep)
        Any[]
    end
    nothing
end
_register_reporting!()
