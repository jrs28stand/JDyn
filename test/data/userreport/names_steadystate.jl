function steadystate(ys, exo, M_, options_)
    n = vec(M_.param_names); @assert n isa Vector{String}
    p = M_.params
    i(s) = findfirst(==(s), M_.param_names)
    @assert indexin(["bet"], M_.param_names) == [2] && "rho" in M_.param_names && M_.param_names.items[1] == "alp" && collect(M_.param_names)[4] == "rho"
    alp, bet, del = p[i("alp")], p[i("bet")], p[i("del")]
    k = ((1/bet-1+del)/alp)^(1/(alp-1)); y = k^alp
    [y-del*k, y, k, 0.0], p, 0
end
