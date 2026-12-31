# The mapping of the reduced form and the screening for identification: matlab/+gsa/{reduced_form_screening,reduced_form_mapping,
# map_identification,monte_carlo_moments,th_moments}.m of Dynare 7.2 (Copyright (C) 2012-2016 European Commission, Copyright (C) 2012-2025
# Dynare Team, GPL-3.0-or-later), ported from pydyn's gsa_mapping.py. reduced_form_mapping.m is ported for `threshold_redform`; its
# ANOVA mapping needs the SS-ANOVA-R toolbox, which is not part of Dynare.

"The saved sample with the reduced-form matrices: `(lpmat, lpmat0, istable, T or nothing)`."
function _gsa_sample_with_T(r::GsaRun, path)
    d = _gsa_load(r, path)
    lpmat, lpmat0 = _gsa_saved_sample(d)
    istable = _gidx(d["istable"])
    T = get(d, "T", nothing)
    if T !== nothing
        T = _garr(T)
        ndims(T) == 2 && !isempty(T) && (T = reshape(T, size(T, 1), size(T, 2), 1))
    end
    lpmat, lpmat0, istable, T
end

# Octave's jet(n)
function _gsa_jet(n::Int)
    hex(c) = "#" * join([string(round(Int, 255 * clamp(v, 0, 1)); base=16, pad=2) for v in c])
    map(1:n) do i
        x = (i - 0.5) / n
        hex((min(4x - 1.5, -4x + 4.5), min(4x - 0.5, -4x + 3.5), min(4x + 0.5, -4x + 2.5)))
    end
end

# ---------------------------------------------------------------------------------------------- figures of the screenings
"`gsa.boxplot(data, [], '.', [], 10)` as curves."
function _gsa_boxplot!(curves, data::Matrix{Float64})
    b = _boxplot_lines(data, 10)
    for (key, color, kind) in ((:quartile, _GSA_BLUE, :line), (:whisker, _GSA_BLUE, :dashed), (:cap, _GSA_BLACK, :line), (:median, _GSA_RED, :line))
        X, Y = getfield(b, key)
        for k in axes(X, 2)
            push!(curves, Curve(X[:, k], Y[:, k]; kind=kind, color=color))
        end
    end
    for key in (:outliers, :outliers2)
        x, y = getfield(b, key)
        isempty(x) || push!(curves, Curve(x, y; kind=:scatter, color=_GSA_RED))
    end
    b
end
"A figure of one boxplot with the names of its columns."
function _gsa_box_figure(r::GsaRun, stem, figtitle, head, data, names)
    _gsa_fig(r) || return nothing
    c = Curve[]
    _gsa_boxplot!(c, data)
    _emit_figures!(r.ws, [Figure(basename(stem), figtitle, 1, 1, [Panel(head, c; xnames=String.(names))])];
                   sub=relpath(joinpath(r.m.mod_dir, dirname(stem)), _gsa_root(r)))
    nothing
end

_gsa_tex_of(r::GsaRun, raw, names) = Dict(n => "\$$(String(get(raw[i], "texName", n)))\$" for (i, n) in enumerate(names))
_gsa_endo_tex(r::GsaRun) = _gsa_tex_of(r, r.m.raw["endogenous"], r.m.endo_names)
_gsa_exo_tex(r::GsaRun) = _gsa_tex_of(r, r.m.raw["exogenous"], r.m.exo_names)

"""
run.m fills the TeX names of namendo, namexo and namlagendo only with `options_.TeX`; both reduced-form analyses read them always
(`gsa-reduced-form-needs-tex`).
"""
function _gsa_needs_tex(r::GsaRun, message)
    if !r.tex && dynare_bug("gsa-reduced-form-needs-tex", r.replicate)
        println("JDyn: Dynare 7.2 needs options_.TeX=1 for the reduced-form analyses of the sensitivity command")
        _gsa_stop(message)
    end
end

# ---------------------------------------------------------------------------------------------- reduced_form_screening.m
function _gsa_reduced_form_screening(r::GsaRun)
    og, m, ns, est = r.og, r.m, r.nshock, r.est
    # the m-file reads the prior sample, also after neighborhood_width
    path, prior = _gsa_sample_file(r), joinpath(r.out, "$(r.name)_prior.mat")
    path != prior && dynare_bug("gsa-screening-prior-file", r.replicate) && (path = prior)
    lpmat, lpmat0, istable, T = _gsa_sample_with_T(r, path)
    kn = size(lpmat, 1)
    names = est.names[ns+1:end]
    if r.tex
        # reduced_form_screening.m gives get_the_name the number of the parameter in M_.params instead of its position among the
        # estimated parameters
        pos = collect(ns+1:length(r.tex_names))
        numbers = Int[k for (_, k, _) in est.groups.p]
        numbers != pos && dynare_bug("gsa-screening-tex-names", r.replicate) && (pos = numbers)
        any(>(length(r.tex_names)), pos) && _gsa_stop("index (_,_): out of bound; value out of bound $(length(r.tex_names))")
        names = r.tex_names[pos]
    end
    endo_dr = m.endo_names[r.order_var]
    lagged = m.endo_names[r.state_var]
    endo_tex, exo_tex = _gsa_endo_tex(r), _gsa_exo_tex(r)
    nspred = r.counts.npred + r.counts.nboth
    sample = hcat(lpmat0, lpmat)
    SA = Vector{Float64}[]
    fig_of = Dict{Tuple{String,Int},_GsaFigure}()

    function panel(y, count_, figname, title)
        s = _morris_measures(sample, y, og["morris_nliv"])[ns+1:end, 1, 1]
        top = isempty(s) ? NaN : maximum(v -> isnan(v) ? -Inf : v, s)
        push!(SA, s ./ (top + eps()))
        v = SA[end]
        f = get!(() -> _GsaFigure("$figname $(count_ ÷ 9 + 1)", 3, 3), fig_of, (figname, count_ ÷ 9 + 1))
        k = min(length(v), 10)
        order = sortperm(-v; alg=MergeSort)[1:k]
        c = f.panels[count_ % 9 + 1][2]
        push!(c, Curve(1:k, v[order]; kind=:bar, color=_GSA_BLUE))
        _gpanel!(f, count_ % 9 + 1, title * ": " * join(names[order], ", "))
    end
    base = _gsa_stem(r, r.out, r.name)
    for v in og["namendo"]
        _gsa_needs_tex(r, "anamendo_tex(1,_): out of bound 0 (dimensions are 0x0)")
        i = findfirst(==(v), endo_dr)
        i === nothing && _gsa_stop("$v is not an endogenous variable of the decision rules")
        for (what, others, sep, word, stem, tstem) in (("exo", og["namexo"], "", "shocks", "vs_shocks", "vs_shock"),
                                                       ("lag", og["namlagendo"], "(-1)", "lagged endogenous", "vs_lags", "vs_lags"))
            count_ = 0
            figname = "$v vs. $word"
            for w in others
                k = what == "exo" ? (w in m.exo_names ? nspred + m.ix[w] : nothing) : findfirst(==(w), lagged)
                k === nothing && continue
                y = _teff(T[i:i, k:k, :], kn, istable)[1]
                size(y, 2) == 0 && continue
                tex = what == "exo" ? exo_tex : endo_tex
                title = r.tex ? "$(endo_tex[v]) vs. $(tex[w])$sep" : "$v vs. $w$sep"
                panel(y, count_, figname, title)
                count_ += 1
                if count_ % 9 == 0
                    full = what == "exo" ? "vs_shock" : stem
                    haskey(fig_of, (figname, count_ ÷ 9)) && _gsa_saveas(r, "$(base)_$(v)_$(full)_$(count_ ÷ 9)", fig_of[(figname, count_ ÷ 9)])
                    _gsa_tex_loader(r, "$(base)_$(v)_$(tstem)_$(count_ ÷ 9)", "reduced_form_screening.m", 1, "$figname $(count_ ÷ 9)",
                                    "$(v)_$(tstem):$(count_ ÷ 9)")
                end
            end
            if count_ % 9 != 0
                fno = count_ ÷ 9 + 1
                _gsa_saveas(r, "$(base)_$(v)_$(stem)_$fno", fig_of[(figname, fno)])
                _gsa_tex_loader(r, "$(base)_$(v)_$(tstem)_$fno", "reduced_form_screening.m", _gsa_textwidth(r) * (count_ % 9 / 3), "$figname $fno",
                                "$(v)_$(tstem):$fno")
            end
        end
    end
    isempty(SA) && _gsa_stop("'SA' undefined")
    _gsa_box_figure(r, "$(base)_redform_screen", "Reduced form screening", "Reduced form screening", Matrix(permutedims(reduce(hcat, SA))), names)
    _gsa_tex_loader(r, "$(base)_redform_screen", "reduced_form_screening.m", 1, "Reduced form screening", "redform_screen:1")
    nothing
end

# ---------------------------------------------------------------------------------------------- reduced_form_mapping.m with a threshold
function _gsa_reduced_form_mapping(r::GsaRun)
    og, m, ns = r.og, r.m, r.nshock
    kind = og["pprior"] != 0 ? "prior" : "mc"
    path = _gsa_sample_file(r)
    lpmat, lpmat0, istable, T = _gsa_sample_with_T(r, path)
    if T === nothing
        stability_mapping!(r)
        T = _gsa_sample_with_T(r, path)[4]
        if T === nothing
            println("The model is too large!")
            println("Reduced form mapping stopped!")
            return
        end
    end
    folder = joinpath(r.out, "redform_$kind")
    mkpath(folder)
    lo, hi = _gsa_vec(og["threshold_redform"])[1:2]
    x0, xx0 = lpmat[istable, :], lpmat0[istable, :]
    endo_dr = m.endo_names[r.order_var]
    lagged = m.endo_names[r.state_var]
    nspred = size(T, 2) - length(m.exo_names)
    endo_tex, exo_tex = _gsa_endo_tex(r), _gsa_exo_tex(r)
    o = Dict{String,Any}("pvalue_ks" => og["ksstat_redform"], "pvalue_corr" => og["alpha2_redform"], "alpha2" => og["alpha2_redform"],
                         "names" => r.plain[ns+1:end], "tex" => r.tex ? r.tex_names[ns+1:end] : nothing, "beha" => "inside threshold",
                         "nobeha" => "outside threshold")
    bracket = " - threshold [$(_num2str(lo)) $(_num2str(hi))]"
    for v in og["namendo"]
        _gsa_needs_tex(r, "anamendo_tex(1): out of bound 0 (dimensions are 0x0)")
        i = findfirst(==(v), endo_dr)
        for (what, others) in (("exo", og["namexo"]), ("lag", og["namlagendo"]))
            lag = what == "lag" ? "lagged " : ""
            for w in others
                println("\n[$v vs $lag$w]")
                k = what == "exo" ? (w in m.exo_names ? nspred + m.ix[w] : nothing) : findfirst(==(w), lagged)
                k === nothing && continue
                y0 = i === nothing ? Float64[] : T[i, k, :]
                if !(!isempty(y0) && maximum(y0) - minimum(y0) > 1e-10)
                    mu = isempty(y0) ? NaN : _gsum(y0) / length(y0)
                    println("This entry in the $(what == "exo" ? "shock" : "transition") matrix is CONSTANT = $(isnan(mu) ? "NaN" : @sprintf("%.3g", mu))")
                    continue
                end
                _gsa_threshold_mapping(r, v, w, lag, y0, x0, xx0, lo, hi, kind, joinpath(folder, "$(v)_vs_$(w)_threshold"), copy(o), bracket,
                                       (endo_tex[v], (what == "exo" ? exo_tex : endo_tex)[w]))
            end
        end
    end
    nothing
end

function _gsa_threshold_mapping(r::GsaRun, v, w, lag, y0, x0, xx0, lo, hi, kind, folder, o, bracket, tex)
    n = length(y0)
    iy = findall(y -> y > lo && y < hi, y0)
    iyc = findall(y -> y <= lo || y >= hi, y0)
    mkpath(folder)
    stem = _gsa_stem(r, folder, "$(r.name)_$(kind)_$(v)_vs_$(w)")
    figtitle = "Reduced Form Mapping (Monte Carlo Filtering): "
    if _gsa_fig(r)
        f = _GsaFigure("$figtitle$v vs $lag$w", 1, 1)
        _gsa_shaded_cdf!(_gpanel!(f, 1, (r.tex ? "$(tex[1]) vs $lag$(tex[2])" : "$v vs $lag$w") * bracket), y0, lo, hi)
        _gsa_saveas(r, stem, f)
        _gsa_tex_loader(r, stem, "reduced_form_mapping.m", 1, "$figtitle$(tex[1]) vs $lag$(tex[2])", "$(kind)_$(v)_vs_$w")
    end
    _gsa_clean(r, folder, "*threshold*.*")
    title = "Reduced Form Mapping (Monte Carlo Filtering) for $v vs $w"
    merge!(o, Dict{String,Any}("name" => "$(kind)_$(v)_vs_$(w)_threshold", "folder" => folder, "title" => title,
           "figtitle" => "$kind Reduced Form Mapping (Monte Carlo Filtering): Parameter(s) driving $v vs $w"))
    found = Int[]
    if !isempty(iy) && !isempty(iyc)
        @printf("%4.1f%% of the %s support matches %s\n", length(iy) / n * 100, kind, title)
        found = _gsa_mcf(r, x0, iy, iyc, o)
        shocks = size(xx0, 2) > 0
        _gsa_save(r, joinpath(folder, "$(r.name)_$(kind)_$(v)_vs_$(w)_threshold"), Pair{String,Any}[     # no extension in the m-file
            "lpmat" => x0[iy, :], "lpmat0" => shocks ? xx0[iy, :] : zeros(0, 0), "istable" => _grow(1:length(iy)), "y0" => _gcol(y0),
            "x0" => x0, "xx0" => shocks ? xx0 : zeros(0, 0), "iy" => _gcol(iy), "iyc" => _gcol(iyc)])
        (length(iy) <= 10 || length(iyc) <= 10) && (found = Int[])
    end
    isempty(found) || return nothing
    span = _gsa_num2str_row([lo, hi])
    if length(iy) <= 10
        println("There are $(isempty(iy) ? "NO MC samples in" : "TOO FEW (<=10) MC samples  in") the desired range [$span]!")
    elseif length(iyc) <= 10
        if isempty(iyc)
            println("ALL MC samples are in the desired range [$span]!")
        else
            println("Almost ALL MC samples are in the desired range [$span]!")
            println("There are TOO FEW (<=10) MC samples OUTSIDE the desired range!")
        end
    end
    o["title"] = "Monte Carlo Filtering for $v vs $w"
    _gsa_deciles_mapping(r, y0, x0, o)
end

# num2str of a row vector (Octave 8.4)
function _gsa_num2str_row(v)
    fin = filter(isfinite, v)
    big_ = isempty(fin) ? 0.0 : maximum(abs, fin)
    special(x) = isnan(x) ? "NaN" : x > 0 ? "Inf" : "-Inf"
    if all(x -> x == floor(x), v)
        nd = big_ > 0 ? floor(Int, log10(big_)) : 0
        nd = min(max(nd + (any(<(0), v) ? 4 : 3), 5), 16)
        return strip(join([isfinite(x) ? lpad(string(Int(x)), nd) : lpad(special(x), nd) for x in v]))
    end
    nd = big_ > 0 ? floor(Int, log10(big_)) : 0
    nd = min(max(nd + 5, 5), 16)
    width = nd + 7 + any(<(0), v)
    fmt = Printf.Format("%$(width).$(nd)g")
    strip(join([isfinite(x) ? Printf.format(fmt, x) : lpad(special(x), width) for x in v]))
end

"`redform_mcf`: the parameters whose distribution differs most between the first and the last decile of the entry."
function _gsa_deciles_mapping(r::GsaRun, y0, x0, o)
    dec = vcat(-Inf, posterior_moments(y0, 0.9)[5], Inf)
    groups = [findall(y -> y > dec[t] && y <= dec[t+1], y0) for t in 1:10]
    proba, _ = _gsa_univariate(x0, groups[1], groups[10])
    ind = findall(<(o["pvalue_ks"]), proba)
    isempty(ind) && (ind = sortperm(proba; alg=MergeSort)[1:min(1, length(proba))])
    ind = ind[sortperm(proba[ind]; alg=MergeSort)]
    n = length(ind)
    nrow = ceil(Int, sqrt(n + 1))
    ncol = nrow * (nrow - 1) > n ? nrow - 1 : nrow
    f = _GsaFigure(o["figtitle"], nrow, ncol)
    cmap = _gsa_jet(10)
    names = r.tex ? o["tex"] : o["names"]
    for (k, j) in enumerate(ind)
        c = _gpanel!(f, k, names[j])
        for t in 1:10
            _gsa_cumplot!(c, x0[groups[t], j], cmap[t])
        end
    end
    stem = _gsa_stem(r, o["folder"], "$(r.name)_$(o["name"])")
    _gsa_saveas(r, stem, f; legend=[("$(t - 1)-dec", cmap[t]) for t in 1:10])
    _gsa_tex_loader(r, stem, "reduced_form_mapping.m", 1, replace(o["figtitle"], "_" => "\\_"), "$(r.name)_$(o["name"])")
    nothing
end

# ---------------------------------------------------------------------------------------------- monte_carlo_moments.m, th_moments.m
"""
`set_shocks_param.m`: `M_.Sigma_e` with the estimated standard deviations and correlations of one draw. It is rebuilt as
`diag(sqrt(diag(Sigma_e))) * Correlation_matrix * diag(sqrt(diag(Sigma_e)))` (not the same last digits as `set_all_parameters`), and like
Dynare's `M_` it carries over from draw to draw.
"""
function _gsa_shocks_param!(S::Matrix{Float64}, C::Matrix{Float64}, r::GsaRun, x::AbstractVector)
    m, names = r.m, r.est.names
    est_corr = Tuple{Int,Int}[]
    for i in eachindex(x)
        if (mt = match(r"^stderr (.+)$", names[i])) !== nothing
            k = findfirst(==(mt.captures[1]), m.exo_names)
            k === nothing || (S[k, k] = x[i]^2)
        end
    end
    for i in eachindex(x)
        (mt = match(r"^corr (.+), (.+)$", names[i])) === nothing && continue
        k1, k2 = findfirst(==(mt.captures[1]), m.exo_names), findfirst(==(mt.captures[2]), m.exo_names)
        (k1 === nothing || k2 === nothing) && continue
        C[k1, k2] = C[k2, k1] = x[i]
        push!(est_corr, (k1, k2), (k2, k1))
    end
    sd = sqrt.([S[k, k] for k in axes(S, 1)])
    for j in axes(S, 2), i in axes(S, 1)
        S[i, j] = (sd[i] * C[i, j]) * sd[j]
    end
    for j in axes(S, 2), i in axes(S, 1)                  # estim_params_.calibrated_covariances
        i != j && m.Sigma_e[i, j] != 0 && !((i, j) in est_corr) && (S[i, j] = m.Sigma_e[i, j])
    end
    S
end

"`[vdec, cc, ac] = monte_carlo_moments(T, lpmatx, dr, M_, options_, estim_params_)` and the shocks' covariance of every draw."
function _gsa_monte_carlo_moments(r::GsaRun, T, shocks, ys)
    m, est = r.m, r.est
    println("monte_carlo_moments: Computing theoretical moments ...")
    ar = _gi(r, "ar")
    ivar = isempty(m.varobs) ? r.order_var : est.obs_decl
    n, nexo, N = length(ivar), length(m.exo_names), size(T, 3)
    o = _moment_options(est, ar)
    o["qz_criterium"] = r.qz
    nx = size(T, 2) - nexo
    vdec, cc, ac = zeros(n, nexo, N), zeros(n, n, N), zeros(n, n * ar, N)
    Sig = Matrix{Float64}(m.Sigma_e)
    Corr = Matrix{Float64}(r.ws.M_["Correlation_matrix"])
    auto = r.og["useautocorr"] != 0
    dr = Dict{String,Any}("ys" => ys, "ghx" => T[:, 1:nx, 1], "ghu" => T[:, nx+1:end, 1], "order_var" => r.order_var, "state_var" => r.state_var)
    R = Rules(m, dr)
    Sigmas = Matrix{Float64}[]
    for j in 1:N
        S = shocks === nothing || r.nshock == 0 ? Matrix{Float64}(m.Sigma_e) : copy(_gsa_shocks_param!(Sig, Corr, r, view(shocks, j, :)))
        push!(Sigmas, S)
        dr["ghx"], dr["ghu"] = T[:, 1:nx, j], T[:, nx+1:end, j]
        R = Rules(m, dr)
        o["nodecomposition"] = nexo < 2
        gamma, stationary = _th_autocovariances(R, S, ivar, o)
        length(stationary) == n || _gsa_stop("horizontal dimensions mismatch ($(length(stationary))x1 vs $(n)x1)")    # z = [m sd s2] of th_moments.m
        g0 = Matrix{Float64}(gamma[1])
        sd = sqrt.(diag(g0))
        nexo > 1 ? (vdec[:, :, j] = 100 .* gamma[ar+2]) : (vdec[:, :, j] .= 100.0)
        c = g0
        if auto
            c = g0 ./ (sd * sd')
            c = c - Diagonal(diag(c)) + Diagonal(diag(g0))
        end
        cc[:, :, j] = triu(c)
        for i in 1:ar
            ac[:, (i-1)*n+1:i*n, j] = auto ? gamma[i+1] : gamma[i+1] .* (sd * sd')
        end
    end
    println("\n... done !")
    vdec, cc, ac, Sigmas
end

# ---------------------------------------------------------------------------------------------- map_identification.m
function _gsa_map_identification(r::GsaRun)
    og, est, m, ns = r.og, r.est, r.m, r.nshock
    path = _gsa_sample_file(r)
    lpmat, lpmat0, istable, T = _gsa_sample_with_T(r, path)
    sample = hcat(lpmat0, lpmat)
    N, morris = size(sample, 1), og["morris"]
    main = joinpath(r.out, "$(r.name)_main_eff.mat")
    ide = joinpath(r.out, "$(r.name)_morris_IDE.mat")
    load = og["load_ident_files"] != 0
    local vdec, cc, ac, mss, yt, j0, ir_vdec, ic_vdec, ir_cc, ic_cc, ir_ac, ic_ac
    if !load
        yys = _garr(_gsa_load(r, path)["yys"])
        mss = _teff(yys[est.obs_decl, istable], N, istable)[1]
        yys = _teff(yys[r.order_var, istable], N, istable)[1]
        T === nothing && return
        shocks = ns > 0 ? lpmat0[istable, :] : nothing
        vdec, cc, ac, Sigmas = _gsa_monte_carlo_moments(r, T, shocks, zeros(m.n_endo))
        morris == 2 && _gsa_local_identification(r, sample[istable, :])
        morris != 1 && length(m.exo_names) > 1 && _gsa_decomposition_figures(r, vdec)
        for j in axes(cc, 1)
            cc[j, j, :] = _standardize(octave_exact() ? _mlog.(cc[j, j, :]) : log.(cc[j, j, :])) ./ 2
        end
        vdec, _, ir_vdec, ic_vdec = _teff(vdec, N, istable)
        cc, _, ir_cc, ic_cc = _teff(cc, N, istable)
        ac, _, ir_ac, ic_ac = _teff(ac, N, istable)
        n, nx = m.n_endo, size(T, 2) - length(m.exo_names)
        A = zeros(n, 2n, length(istable))
        ns1 = r.counts.nstatic
        A[:, ns1+1:ns1+nx, :] = T[:, 1:nx, :]
        for j in 1:length(istable)
            B = T[:, nx+1:end, j]
            V = octave_exact() ? omtimes(omtimes(B, Sigmas[j]), B; tb=true) : B * Sigmas[j] * B'
            A[:, n+1:end, j] = triu(V)
        end
        yt, j0, _, _ = _teff(A, N, istable)
        # map_identification.m prepends the steady states to yt but keeps j0, the number of columns of the matrices alone
        yt = hcat(yys, yt)
        _gsa_save(r, main, Pair{String,Any}["ac" => ac, "cc" => cc, "vdec" => vdec, "yt" => yt, "mss" => mss])
    else
        vdec = _garr(_gsa_load(r, main)["vdec"])
    end
    morris == 2 && return
    morris == 1 || _gsa_stop("gsa/map_identification: unsupported option morris=$(Int(morris))")
    nliv = og["morris_nliv"]
    names = r.tex ? r.tex_names : est.names
    base = _gsa_stem(r, r.out, r.name)
    function box(title, data, head, stem)
        _gsa_box_figure(r, "$(base)_$stem", "Screening identification: $title", head, data, names)
        _gsa_tex_loader(r, "$(base)_$stem", "map_ident_.m", 1, "Screening identification: $title", "$stem:1")
    end
    measures(y) = _morris_measures(sample, y, nliv)
    fmax(v) = (w = filter(!isnan, v); isempty(w) ? NaN : maximum(w))
    if !isempty(vdec)
        if !load
            SA = permutedims(measures(vdec)[:, 1, :])
            _gsa_save(r, ide, Pair{String,Any}["SAvdec" => SA, "vdec" => vdec, "ir_vdec" => _gcol(ir_vdec), "ic_vdec" => _gcol(ic_vdec)])
        else
            SA = _garr(_gsa_load(r, ide)["SAvdec"])
        end
        box("variance decomposition", SA, "Elementary effects variance decomposition", "morris_vdec")
    else
        _gsa_save(r, ide, Pair{String,Any}["vdec" => vdec])
    end
    if !load
        SA = permutedims(measures(hcat(mss, cc, ac))[:, 1, :])
        for i in axes(SA, 1)
            SA[i, :] ./= fmax(SA[i, :])
        end
        _gsa_append(r, ide, Pair{String,Any}["SAcc" => SA, "cc" => cc, "ir_cc" => _gcol(ir_cc), "ic_cc" => _gcol(ic_cc)])
        _gsa_append(r, ide, Pair{String,Any}["ac" => ac, "ir_ac" => _gcol(ir_ac), "ic_ac" => _gcol(ic_ac)])
    else
        SA = _garr(_gsa_load(r, ide)["SAcc"])
    end
    box("theoretical moments", SA, "Elementary effects in the moments", "morris_moments")
    if !load
        M = measures(yt[:, 1:j0])
        # the maxima run over the parameters, one per column of yt
        top = [fmax(M[:, 1, c]) for c in axes(M, 3)]
        tops = [fmax(M[:, 3, c]) for c in axes(M, 3)]
        SA = M[:, 1, :] ./ top'
        _gsa_append(r, ide, Pair{String,Any}["SAnorm" => SA, "SAmunorm" => M[:, 2, :] ./ top', "SAsignorm" => M[:, 3, :] ./ tops'])
    else
        SA = _garr(_gsa_load(r, ide)["SAnorm"])
    end
    box("model", Matrix(permutedims(SA)), "Elementary effects in the model", "morris_par")
    nothing
end

function _gsa_decomposition_figures(r::GsaRun, vdec)
    m = r.m
    obs = m.varobs
    names = r.tex ? [_gsa_endo_tex(r)[v] for v in obs] : obs
    base = _gsa_stem(r, r.out, "$(r.name)_vdec_exo_")
    f = _GsaFigure("Variance decomposition shocks", 2, 3)
    nexo = length(m.exo_names)
    for j in 1:nexo
        k = (j - 1) % 6 + 1
        k == 1 && (f = _GsaFigure("Variance decomposition shocks", 2, 3))
        c = _gpanel!(f, k, m.exo_names[j] * " (" * join(names, ", ") * ")")
        _gsa_boxplot!(c, Matrix(permutedims(vdec[:, j, :])))
        if k == 6 || j == nexo
            fno = (j - 1) ÷ 6 + 1
            _gsa_saveas(r, "$base$fno", f)
            _gsa_tex_loader(r, "$base$fno", "map_ident_.m", _gsa_textwidth(r) * min(k / 3, 1), "Variance decomposition shocks", "vdec_exo:$fno")
        end
    end
    nothing
end

"`identification.run(M_, oo_, options_, bayestopt_, estim_params_, options_ident, [lpmatx lpmat(istable,:)])`."
function _gsa_local_identification(r::GsaRun, draws)
    opts = Dict{String,Any}("load_ident_files" => r.og["load_ident_files"], "useautocorr" => r.og["useautocorr"], "ar" => _gf(r, "ar"),
                            "no_identification_minimal" => 1, "no_identification_spectrum" => 1)
    for k in ("nodisplay", "nograph")
        v = _gopt(r, k)
        v === nothing || (opts[k] = v)
    end
    out = _identification_run!(r.m, Dict{String,Any}("statementName" => "identification", "options" => opts); rng=r.rng,
                         warn=msg -> warn_once(r.m, "identification: " * msg), tex=r.tex, sample=Matrix{Float64}(draws), inherited=_id_inherited(r.ws))
    out !== nothing && !isempty(out[:sto]) && println("Sample check OK. Largest difference: 0")
end
