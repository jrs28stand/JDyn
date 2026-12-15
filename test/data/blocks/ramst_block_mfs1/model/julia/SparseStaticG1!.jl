function SparseStaticG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 5
    @assert length(g1_v) == 10
    @assert length(y) == 5
    @assert length(x) == 3
    @assert length(params) == 7
@inbounds begin
g1_v[1]=1;
g1_v[2]=T[5]-T[4]*T[5];
g1_v[3]=1-params[5]*x[1]*get_power_deriv(y[2],params[1],1)-(1-params[3]);
g1_v[4]=(-(T[1]*T[2]*params[5]*params[1]*y[5]*get_power_deriv(y[2],params[1]-1,1)));
g1_v[5]=1;
g1_v[6]=(-params[7]);
g1_v[7]=(-params[7]);
g1_v[8]=1-params[6];
g1_v[9]=(-(T[1]*T[2]*T[3]*params[5]*params[1]));
g1_v[10]=1;
end
    return nothing
end

