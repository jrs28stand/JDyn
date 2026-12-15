function SparseDynamicG2!(T::Vector{<: Real}, g2_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 9
    @assert length(g2_v) == 8
    @assert length(y) == 15
    @assert length(x) == 3
    @assert length(params) == 7
@inbounds begin
g2_v[1]=(-(params[5]*x[1]*get_power_deriv(y[2],params[1],2)));
g2_v[2]=(-(params[5]*T[7]));
g2_v[3]=get_power_deriv(y[6],(-params[2]),2);
g2_v[4]=(-(T[5]*get_power_deriv(y[11],(-params[2]),2)));
g2_v[5]=(-(T[6]*T[9]));
g2_v[6]=(-(T[6]*T[2]*params[5]*params[1]*T[3]));
g2_v[7]=(-(T[4]*T[2]*params[5]*params[1]*y[15]*get_power_deriv(y[7],params[1]-1,2)));
g2_v[8]=(-(T[4]*T[2]*params[5]*params[1]*T[8]));
end
    return nothing
end

