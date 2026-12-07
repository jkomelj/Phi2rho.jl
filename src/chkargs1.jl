"""
    chkargs1(h, a, opt)

Validate the arguments for the `owent` function.

This internal function is a port of the `chkArgs1` function from the R
programming language. Further details and theoretical background can be
found in the documentation of the R package [Phi2rho](https://r-project.org).
"""
function chkargs1(h, a, opt::Bool)
  h = h isa Number ? [h] : convert(Vector, h)
  a = (a isa Number || a isa Missing) ? [a] : convert(Vector, a)
  a_clean = filter(!ismissing, a)
  len_h = length(h)
  @assert len_h >= 1 "Length of 'h' must be at least 1" 
  type_h = eltype(h)
  @assert type_h <: Number "Input data 'h' must contain only numeric values"
  @assert !any(isnan, h) "Input data 'h' must not contain NaN"
  @assert length(a_clean) >= 1 "At least one component of 'a' must not be missing"   
  type_a = eltype(a_clean)
  @assert type_a <: Number "Input data 'a' must contain only numeric values or missing"
  @assert !any(isnan, a_clean) "Input data 'a' must not contain NaN"
  len_a = length(a)
  if len_h > 1 && len_a > 1
    @assert(len_h == len_a,
      "Lengths of 'h' and 'a' must be equal if both are vectors")
  end
  is_integer(T) = T <: Integer
  final_type = if is_integer(type_h) && is_integer(type_a)
    Float64
  elseif is_integer(type_h)
    type_a
  elseif is_integer(type_a)
    type_h
  else
    @assert type_h == type_a """
      Types of 'h' ($type_h) and 'a' ($type_a) mismatch.
      Mixing Float64 and BigFloat is not allowed."""
    type_h
  end
  h = convert(Vector{final_type}, h)
  target_type = any(ismissing, a) ? Union{Missing, final_type} : final_type
  a = convert(Vector{target_type}, a)
  a_clean = filter(!ismissing, a)
  if final_type == BigFloat
    prec = precision(h[1])
    @assert all(x -> precision(x) == prec, h)
      "All components of 'h' must have the same precision"
    @assert all(x -> precision(x) == prec, a_clean)
      "All components of 'a' must have the same precision as 'h'"
  end
  len = max(len_h, len_a)
  (len_h == 1 && len > 1) && (h = fill(h[1], len))
  (len_a == 1 && len > 1) && (a = fill(a[1], len))
  return h, a, len, true
end
