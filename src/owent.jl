raw"""
    owent(h, a; opt=true, fun=:mowent, max_iter=5000, silent=false)

Computes Owen's T function $T(h, a)$, which represents the probability that 
$X > h$ and $0 < Y < aX$, where $X$ and $Y$ are independent standard normal
random variables.

# Arguments
- `h`: Vector or scalar of location parameters 
  (supports `Float64`, `Double64`, and `BigFloat` accuracy).
- `a`: Vector or scalar of Owen's scaling parameters 
  (must match the type of `h`).
- `opt::Bool`: If `true`, enables accelerated (transformed) series calculations.
- `fun::Symbol`: Which internal worker algorithm to use (`:mowent`, `:towent`,
  or `:vowent`).
- `max_iter::Int`: Maximum number of iterations for the series computation.
- `silent::Bool`: If `true`, suppresses warning messages regarding convergence.

# Details
If `h` and `a` are both vectors, they must be of the same length. If one of
`h` and `a` is a vector and the other is a scalar, the latter is replicated to
the length of the former. The calculation is performed component-wise.

# Returns
A `Tuple` containing:
- `z`: A vector or scalar of the computed function values (of the same type
  as the input data).
- `n`: A vector or scalar of integers tracking the number of iterations
  performed per element.
"""
function owent(h, a; opt::Bool = true, fun::Symbol = :mowent,
               max_iter::Int = MAX_ITER[], silent::Bool = false)
  all_scalars = !(h isa AbstractArray) && !(a isa AbstractArray)
  # chkargs1 returns new normalized vectors without mutating the caller's inputs
  h, a, len_org, _ = chkargs1(h, a, opt)
  if !(fun in (:mowent, :towent, :vowent))
    throw(ArgumentError("The 'fun' parameter must be one of: :mowent, :towent, :vowent"))
  end
   
  elt = eltype(h)
  if elt === BigFloat
    set_all_threads_precision!(precision(h[1]))
  end
  cns = init_constants(elt)
  (; fl_0, fl_1, fl_m1, sqrt_2, fl_2pi) = cns

  # M is safe threshold to prevent overflow in h^2, a^2, (1/a)^2, and (a*h)^2
  M    = ldexp(fl_1, exponent(floatmax(elt)) ÷ 2 - 2)
  invM = inv(M)
   
  OutType = Missing <: eltype(a) ? Union{Missing, elt} : elt
  z   = Vector{OutType}(undef, len_org) 
  n   = zeros(Int, len_org)  
  i   = falses(len_org)
  len = 0

  @inbounds for idx in 1:len_org
    if ismissing(a[idx])
      z[idx] = missing
    elseif iszero(h[idx])  
      z[idx] = atan(a[idx]) / fl_2pi
    elseif abs(h[idx]) > M
      z[idx] = fl_0
    elseif abs(a[idx]) > M
      # Asymptotic limit as |a| -> Inf: sgn(a) * (1 - Phi(|h|)) / 2
      z[idx] = sgn(a[idx], fl_1, fl_m1) * (1 - norm_cdf(abs(h[idx]), sqrt_2)) / 2
    elseif abs(a[idx]) < invM || abs(a[idx] * h[idx]) > M
      z[idx] = fl_0 # Underflows to 0 for tiny |a| or extreme |a * h|
    else
      i[idx] = true
      len += 1
    end
  end 
   
  if len > 0
    # Pack active elements into contiguous, non-missing vectors and precompute CDFs
    hh  = Vector{elt}(undef, len)
    aa  = Vector{elt}(undef, len)
    ph  = Vector{elt}(undef, len)
    pah = Vector{elt}(undef, len)

    pos = 1
    @inbounds for idx in 1:len_org
      if i[idx]
        hi       = h[idx]
        ai       = a[idx]
        hh[pos]  = hi
        aa[pos]  = ai
        ph[pos]  = norm_cdf(hi, sqrt_2)
        pah[pos] = fprx(ai, hi, fun, opt, fl_0, sqrt_2)
        pos += 1
      end
    end
    
    # Dispatch to the selected internal worker algorithm
    w_res, n_res = if fun == :mowent
      mowent(hh, aa, ph, pah, opt, max_iter, cns)
    elseif fun == :towent
      towent(hh, aa, ph, pah, opt, max_iter, cns)
    else # :vowent
      vowent(hh, aa, ph, pah, opt, max_iter, cns)
    end
        
    # Scatter computed results and iteration counts back to their original indices
    n_act = 1
    @inbounds for idx in 1:len_org
      if i[idx]
        z[idx] = w_res[n_act]
        n[idx] = n_res[n_act]
        n_act += 1
      end
    end
        
    # When called from R, stdout is not redirected. To prevent the
    # warning from being lost, R itself handles the warning output.
    if !silent && any(==(-1), n_res)
      @warn """
      Maximum number of iterations ($max_iter) reached.
      Some components did not converge."""
    end
  end
   
  return all_scalars ? (z[1], n[1]) : (z, n)
end
