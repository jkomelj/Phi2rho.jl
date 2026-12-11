# Compute Owen's delta(x, y) indicator: 0.5 if xy < 0 (or one is 0 and
# the other < 0), else 0
@inline function delta(x::T, y::T, fl_0::T) where {T}
  xy = x * y
  return (xy < 0 || (iszero(xy) && (x + y < 0))) ? T(0.5) : fl_0
end

# Evaluate edge/asymptotic T(h, r) directly as an offset, or queue parameters
# for batch series expansion
@inline function offset!(h_wrk, r_wrk, ph_wrk, prh_wrk, pos::Int,
                         h_val::T, r_val::T, ph_val::T, fun::Symbol,
                         opt::Bool, M::T, invM::T, cns) where {T}
  (; fl_0, fl_1, fl_m1, sqrt_2, fl_2pi) = cns
  h_out   = fl_0
  r_out   = fl_0
  ph_out  = fl_0
  prh_out = fl_0
  off     = fl_0

  if iszero(h_val)
    off = atan(r_val) / fl_2pi
  elseif abs(h_val) > M
    # off remains 0
  elseif abs(r_val) > M
    # Asymptotic limit as |r| -> Inf: sgn(r) * (1 - Phi(|h|)) / 2
    off = sgn(r_val, fl_1, fl_m1) * (1 - norm_cdf(abs(h_val), sqrt_2)) / 2
  elseif abs(r_val) < invM || abs(r_val * h_val) > M
    # Underflows to 0 for tiny |r| or extreme |r * h|; off remains 0
  else
    # Queue valid finite term for batch series evaluation
    h_out   = h_val
    r_out   = r_val
    ph_out  = ph_val
    prh_out = fprx(r_val, h_val, fun, opt, fl_0, sqrt_2)
  end

  @inbounds begin
    h_wrk[pos]   = h_out
    r_wrk[pos]   = r_out
    ph_wrk[pos]  = ph_out
    prh_wrk[pos] = prh_out
  end
  return off
end

raw"""
    Phi2xy(x, y, rho; opt=true, fun=:mowent, max_iter=5000, silent=false)

Computes the bivariate normal cumulative distribution function $\Phi_2(x, y, \rho)$,
representing the integral over the region $(-\infty, x] \times (-\infty, y]$.

# Arguments
- `x`: Vector or scalar of upper integration limits for the first variable
  (supports `Float64`, `Double64`, and `BigFloat` accuracy).
- `y`: Vector or scalar of upper integration limits for the second variable
  (must match the type of `x`).
- `rho`: Vector or scalar of correlation coefficients (must match the type of
  `x` and satisfy $|\rho| \le 1$).
- `opt::Bool`: If `true`, enables accelerated series expansion methods.
- `fun::Symbol`: Which internal worker algorithm to use for the underlying Owen's
  T evaluation (`:mowent`, `:towent`, or `:vowent`).
- `max_iter::Int`: Maximum number of iterations for the underlying series.
- `silent::Bool`: If `true`, suppresses warning messages regarding convergence.

# Details
Among `x`, `y`, and `rho`, all vector arguments must have the same length, while
any scalar arguments are replicated to match that length. The calculation is
performed component-wise.

# Returns
A `Tuple` containing:
- `z`: A vector or scalar of the computed bivariate probabilities (of the same
  type as the input data).
- `n`: A vector or scalar of integers tracking the max iterations performed
  during the internal evaluations.
"""
function Phi2xy(x, y, rho; opt::Bool = true, fun::Symbol = :mowent, 
                max_iter::Int = MAX_ITER[], silent::Bool = false)  
  all_scalars = !(x isa AbstractArray) && !(y isa AbstractArray) && !(rho isa AbstractArray)
  # chkargs2 returns new normalized vectors without mutating the caller's inputs
  x, y, rho, px, py, dim, _ = chkargs2(x, y, rho, opt) 
  if !(fun in (:mowent, :towent, :vowent))
    throw(ArgumentError("The 'fun' parameter must be one of: :mowent, :towent, :vowent"))
  end

  # Sync precision across all worker threads when using BigFloat and initialize constants
  elt = eltype(x)
  if elt === BigFloat
    set_all_threads_precision!(precision(x[1]))
  end
  cns = init_constants(elt)
  (; fl_0, fl_1, fl_m1, sqrt_2, fl_2pi) = cns
    
  has_missing = Missing <: eltype(rho)
  res_type    = has_missing ? Union{Missing, elt} : elt
  z           = Vector{res_type}(undef, dim)
  n           = zeros(Int, dim)
  mode        = zeros(UInt8, dim)

  # Pass 1: handle special cases directly and classify remaining elements
  # (2 vs. 4 T-evaluations)
  total_tasks = 0
  @inbounds for idx in 1:dim
    r = rho[idx]
    if ismissing(r)
      z[idx] = missing
      continue
    end

    xi = x[idx]
    yi = y[idx]

    # Exact closed-form boundary and degenerate correlation cases
    if xi == -Inf || yi == -Inf
      z[idx] = fl_0
    elseif xi == Inf
      z[idx] = py[idx]
    elseif yi == Inf
      z[idx] = px[idx]
    elseif iszero(r)
      z[idx] = px[idx] * py[idx]
    elseif r == 1
      z[idx] = min(px[idx], py[idx])
    elseif r == -1
      z[idx] = max(px[idx] + py[idx] - 1, fl_0)
    elseif iszero(xi) && iszero(yi)
      z[idx] = elt(0.25) + asin(r) / fl_2pi # Sheppard's theorem at origin
    else
      # Evaluate bivariate density phi_2(x, y, r) to detect numerical
      # cancellation near |r| -> 1
      val = 1 - r * r
      q   = (xi * xi - 2 * r * xi * yi + yi * yi) / (2 * val)
      phi = exp(-q) / (fl_2pi * sqrt(val))
      # If phi > 1 or val underflows to 0 (NaN), split into two
      # lower-correlation problems (4 tasks)
      if isnan(phi) || phi > 1
        mode[idx] = r < 0 ? 0x03 : 0x02
        total_tasks += 4
      else
        mode[idx] = 0x01
        total_tasks += 2
      end
    end
  end

  if total_tasks > 0
    # Safe overflow threshold for squared intermediate quantities
    M    = ldexp(fl_1, exponent(floatmax(elt)) ÷ 2 - 2)
    invM = inv(M)

    h_wrk   = Vector{elt}(undef, total_tasks)
    r_wrk   = Vector{elt}(undef, total_tasks)
    ph_wrk  = Vector{elt}(undef, total_tasks)
    prh_wrk = Vector{elt}(undef, total_tasks)

    # Pass 2: fill worker arrays and store constant base terms in z[idx]
    pos = 1
    @inbounds for idx in 1:dim
      m = mode[idx]
      m == 0x00 && continue

      if m == 0x01
        # Standard Owen representation:
        # Phi_2(x, y, r) = (Phi(x) + Phi(y))/2 - delta(x, y) - T(x, rx) - T(y, ry)
        xi = x[idx]
        yi = y[idx]
        ri = rho[idx]
        rx = frx(xi, yi, ri, fl_1, fl_m1)
        ry = frx(yi, xi, ri, fl_1, fl_m1)

        off1 = offset!(h_wrk, r_wrk, ph_wrk, prh_wrk, pos,
                       xi, rx, px[idx], fun, opt, M, invM, cns)
        off2 = offset!(h_wrk, r_wrk, ph_wrk, prh_wrk, pos + 1,
                       yi, ry, py[idx], fun, opt, M, invM, cns)

        z[idx] = (px[idx] + py[idx]) / 2 - delta(xi, yi, fl_0) - (off1 + off2)
        pos += 2
      else # m == 0x02 (rho >= 0) or m == 0x03 (rho < 0)
        # Split high-|rho| evaluation via
        # Phi_2(u, v, |r|) = Phi_2(w, v, r_new) + Phi_2(-w, u, r_new)
        ri    = rho[idx]
        s_r   = sgn(ri, fl_1, fl_m1)
        u     = x[idx]
        v     = y[idx] * s_r
        abs_r = abs(ri)
        w     = (u - v) / sqrt(2 * (1 - abs_r))
        r_new = -sqrt((1 - abs_r) / 2)

        pw = norm_cdf(w, sqrt_2)
        pv = (1 - s_r) / 2 + s_r * py[idx] # Phi(v) = Phi(y) if r >= 0, else 1 - Phi(y)

        # Queue 2 T-terms for Phi_2(w, v, r_new)
        rx1  = frx(w, v, r_new, fl_1, fl_m1)
        ry1  = frx(v, w, r_new, fl_1, fl_m1)
        off1 = offset!(h_wrk, r_wrk, ph_wrk, prh_wrk, pos,
                       w, rx1, pw, fun, opt, M, invM, cns)
        off2 = offset!(h_wrk, r_wrk, ph_wrk, prh_wrk, pos + 1,
                       v, ry1, pv, fun, opt, M, invM, cns)

        # Queue 2 T-terms for Phi_2(-w, u, r_new)
        rx2  = frx(-w, u, r_new, fl_1, fl_m1)
        ry2  = frx(u, -w, r_new, fl_1, fl_m1)
        off3 = offset!(h_wrk, r_wrk, ph_wrk, prh_wrk, pos + 2,
                       -w, rx2, 1 - pw, fun, opt, M, invM, cns)
        off4 = offset!(h_wrk, r_wrk, ph_wrk, prh_wrk, pos + 3,
                       u, ry2, px[idx], fun, opt, M, invM, cns)

        base1  = (pw + pv) / 2 - delta(w, v, fl_0) - (off1 + off2)
        base2  = ((1 - pw) + px[idx]) / 2 - delta(-w, u, fl_0) - (off3 + off4)
        z[idx] = base1 + base2
        pos += 4
      end
    end

    # Dispatch all queued T(h, r) evaluations in a single batched call
    w_res, n_res = if fun == :mowent
      mowent(h_wrk, r_wrk, ph_wrk, prh_wrk, opt, max_iter, cns)
    elseif fun == :towent
      towent(h_wrk, r_wrk, ph_wrk, prh_wrk, opt, max_iter, cns)
    else # :vowent
      vowent(h_wrk, r_wrk, ph_wrk, prh_wrk, opt, max_iter, cns)
    end

    # Pass 3: combine worker results into final z and aggregate iteration counts n
    pos = 1
    @inbounds for idx in 1:dim
      m = mode[idx]
      m == 0x00 && continue

      if m == 0x01
        z[idx] -= (w_res[pos] + w_res[pos + 1])
        nx = n_res[pos]
        ny = n_res[pos + 1]
        n[idx] = (nx == -1 || ny == -1) ? -1 : max(nx, ny)
        pos += 2
      else
        val = z[idx] - (w_res[pos] + w_res[pos + 1] + w_res[pos + 2] + w_res[pos + 3])
        # For negative rho (m == 0x03), apply Phi_2(x, y, r) = Phi(x) - Phi_2(x, -y, -r)
        z[idx] = (m == 0x03) ? px[idx] - val : val

        nx = n_res[pos]
        ny = n_res[pos + 1]
        n1 = (nx == -1 || ny == -1) ? -1 : max(nx, ny)

        nx = n_res[pos + 2]
        ny = n_res[pos + 3]
        n2 = (nx == -1 || ny == -1) ? -1 : max(nx, ny)

        n[idx] = (n1 == -1 || n2 == -1) ? -1 : n1 + n2
        pos += 4
      end
    end

    if !silent && any(==(-1), n)
      @warn """
      Maximum number of iterations ($max_iter) reached.
      Some components did not converge."""
    end
  end

  return all_scalars ? (z[1], n[1]) : (z, n)
end
