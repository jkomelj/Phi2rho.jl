"""
    chkargs2(x, y, rho, opt)

Validate the arguments for the `Phi2xy` function.

This internal function is a port of the `chkArgs2` function from the R
programming language. Further details and theoretical background can be
found in the documentation of the R package [Phi2rho](https://r-project.org).
"""
function chkargs2(x, y, rho, opt::Bool)
  x = x isa Number ? [x] : convert(Vector, x)
  y = y isa Number ? [y] : convert(Vector, y)
  r = (rho isa Number || rho isa Missing) ? [rho] : convert(Vector, rho)
  r_clean = filter(!ismissing, r) 
  len_x = length(x)
  @assert len_x >= 1 "Length of 'x' must be at least 1"
  type_x = eltype(x)
  @assert type_x <: Number "Input data 'x' must contain only numeric values"
  @assert !any(isnan, x) "Input data 'x' must not contain NaN"
  len_y = length(y)
  @assert len_y >= 1 "Length of 'y' must be at least 1"
  type_y = eltype(y)
  @assert type_y <: Number "Input data 'y' must contain only numeric values"
  @assert !any(isnan, y) "Input data 'y' must not contain NaN"
  @assert length(r_clean) >= 1 "At least one component of 'rho' must not be missing"   
  type_r = eltype(r_clean)
  @assert type_r <: Number "Input data 'rho' must contain only numeric values or missing"
  @assert(all(val -> abs(val) <= 1, r_clean),
    "All non-missing components of 'rho' must satisfy abs(rho) <= 1")
  if len_x > 1 && len_y > 1
    @assert(len_x == len_y,
      "Lengths of 'x' and 'y' must be equal if both are vectors")
  end
  len_r = length(r)
  if len_x > 1 && len_r > 1
    @assert(len_x == len_r,
      "Lengths of 'x' and 'rho' must be equal if both are vectors")
  end
  if len_y > 1 && len_r > 1
    @assert(len_y == len_r,
      "Lengths of 'y' and 'rho' must be equal if both are vectors")
  end
  is_integer(T) = T <: Integer
  final_type = if is_integer(type_x) && is_integer(type_y) && is_integer(type_r)
    Float64
  elseif is_integer(type_x) && is_integer(type_y)
    type_r
  elseif is_integer(type_x) && is_integer(type_r)
    type_y
  elseif is_integer(type_y) && is_integer(type_r)
    type_x
  elseif is_integer(type_x)
    @assert type_y == type_r """
      Types of 'y' ($type_y) and 'rho' ($type_r) mismatch.
      Mixing Float64 and BigFloat is not allowed."""
    type_y
  elseif is_integer(type_y)
    @assert type_x == type_r """
      Types of 'x' ($type_x) and 'rho' ($type_r) mismatch.
      Mixing Float64 and BigFloat is not allowed."""
    type_x
  elseif is_integer(type_r)
    @assert type_x == type_y """
      Types of 'x' ($type_x) and 'y' ($type_y) mismatch.
      Mixing Float64 and BigFloat is not allowed."""
    type_x
  else
    @assert type_x == type_y && type_x == type_r """
      Types of 'x' ($type_x), 'y' ($type_y) and 'rho' ($type_r) mismatch.
      Mixing Float64 and BigFloat is not allowed."""
    type_x
  end
  x = convert(Vector{final_type}, x)
  y = convert(Vector{final_type}, y)
  target_type = any(ismissing, r) ? Union{Missing, final_type} : final_type
  r = convert(Vector{target_type}, r)
  if final_type == BigFloat
    prec = precision(x[1])
    @assert(all(val -> precision(val) == prec, x),
      "All components of 'x' must have the same precision")
    @assert(all(val -> precision(val) == prec, y),
      "All components of 'y' must have the same precision as 'x'")
    @assert(all(val -> ismissing(val) || precision(val) == prec, r),
      "All components of 'rho' must have the same precision as 'x'")
  end    
  sqrt_2 = sqrt(final_type(2)) 
  px  = [norm_cdf(v, sqrt_2) for v in x]
  py  = [norm_cdf(v, sqrt_2) for v in y]
  len = max(len_x, len_y, len_r)
  (len_x == 1 && len > 1) && (x  = fill(x[1],  len))
  (len_y == 1 && len > 1) && (y  = fill(y[1],  len))
  (len_r == 1 && len > 1) && (r  = fill(r[1],  len))
  (len_x == 1 && len > 1) && (px = fill(px[1], len))
  (len_y == 1 && len > 1) && (py = fill(py[1], len))
  return x, y, r, px, py, len, true
end
