function SparseStaticG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 4
    @assert length(g1_v) == 11
    @assert length(y) == 5
    @assert length(x) == 1
    @assert length(params) == 9
@inbounds begin
g1_v[1]=params[3]*T[1]*T[2];
g1_v[2]=(-T[3]);
g1_v[3]=1-params[5];
g1_v[4]=(1-params[2]+T[2])*params[3]*T[4]-T[4];
g1_v[5]=exp(y[2]);
g1_v[6]=exp(y[3]);
g1_v[7]=params[3]*T[1]*params[1]*exp(y[1])*exp(y[4])*get_power_deriv(exp(y[4]),params[1]-1,1);
g1_v[8]=exp(y[4])-(1-params[2])*exp(y[4])-exp(y[1])*exp(y[4])*get_power_deriv(exp(y[4]),params[1],1);
g1_v[9]=(-(exp(y[4])-(1-params[2])*exp(y[4])));
g1_v[10]=(-(params[3]*(1-params[2])-1));
g1_v[11]=1;
end
    return nothing
end

