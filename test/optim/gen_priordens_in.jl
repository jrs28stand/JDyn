using MAT, JDyn, Random
rng = MersenneTwister(5)
trials = []
for k in 1:200
    n = 16
    shapes = rand(rng, [1,2,3,4,5,6,8], n)
    p1 = Float64[]; p2 = Float64[]; p3 = Float64[]; p4 = Float64[]
    for s in shapes
        if s==1; push!(p1,0.2+0.6*rand(rng)); push!(p2,0.05+0.1*rand(rng)); push!(p3,0.0); push!(p4,1.0)
        elseif s==2; push!(p1,0.5+rand(rng)); push!(p2,0.2+0.3*rand(rng)); push!(p3,0.0); push!(p4,Inf)
        elseif s==3; push!(p1,rand(rng)); push!(p2,0.1+rand(rng)); push!(p3,-Inf); push!(p4,Inf)
        elseif s==4||s==6; push!(p1,0.3+rand(rng)); push!(p2,0.5+2rand(rng)); push!(p3,0.0); push!(p4,Inf)
        elseif s==5; push!(p1,NaN); push!(p2,NaN); push!(p3,0.0); push!(p4,2.0)
        else; push!(p1,0.5+rand(rng)); push!(p2,0.2+0.2*rand(rng)); push!(p3,0.0); push!(p4,Inf); end
    end
    pr = JDyn.Prior(shapes, p1, p2, p3, p4)
    x = Float64[]
    for i in 1:n
        s=shapes[i]
        push!(x, s==1 ? 0.1+0.8rand(rng) : s==3 ? randn(rng) : s==5 ? 2rand(rng) : 0.2+2rand(rng))
    end
    push!(trials, (Float64.(shapes), pr.p3, pr.p4, pr.p6, pr.p7, x, vcat([JDyn.logpdf(pr, x), sum(JDyn.logpdf_each(pr, x))], JDyn.logpdf_each(pr, x))))
end
matwrite("/tmp/pd_in.mat", Dict(("S","P3","P4","P6","P7","X","R") .=> (reduce(hcat, [t[i] for t in trials])' for i in 1:7)))
