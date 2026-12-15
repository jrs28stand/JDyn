function set_auxiliary_variables!(y, x, params)
#
# Computes auxiliary variables of the static model
#
@inbounds begin
y[5]=x[1];
end
end
