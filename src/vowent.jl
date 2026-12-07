raw"""
    vowent(h, r, ph, prh, transf, max_iter, cns)

Calculate Owen's function $T(h, r)$. 

This internal function is a port of the `vOwenT` function from the R
programming language. Further details and theoretical background can be
found in the documentation of the R package [Phi2rho](https://r-project.org).

The calling function ensures that `h` and `r` are of the same length and provides 
the normal CDF values for `h` and `r * h` via the `ph` and `prh` parameters,
respectively.

# Warnings
Special cases involving zero or infinite values for `h` or `r` may not be evaluated 
correctly by this internal algorithm. However, the calling function handles all 
such edge cases beforehand, ensuring that these inputs can never actually reach the 
execution loop.

# Types and Precision
Parameter checking in the calling function ensures that `h` and `r` share the exact 
same abstract type (e.g., `Float64`, `Double64`, or `BigFloat`) and possess identical 
bit precision (in the case of `BigFloat`). Due to Julia's type promotion system, all 
internal variables automatically inherit the correct concrete type and precision 
level during calculation.
"""
function vowent(h::AbstractVector{T}, r::AbstractVector{T},
                ph::AbstractVector{T}, prh::AbstractVector{T},
                transf::Bool, max_iter::Int, cns) where T <: AbstractFloat
  (; fl_0, fl_1, fl_m1, sqrt_2, fl_2pi, sqrt_2pi) = cns

  len = length(h)
  s = Vector{T}(undef, len)
  n = fill(-1, len)

  # Pre-allocate mutable scratch variables per thread for zero-allocation BigFloat math
  nt = Threads.nthreads()
  scratch = [init_scratch(T, fl_1) for _ in 1:nt]

  # Static scheduling guarantees each thread safely owns its scratch[tid] buffer
  Threads.@threads :static for tid in 1:nt
    hi, ri, hh, a, b, p, z, u, v, t = scratch[tid]

    @inbounds for idx in tid:nt:len
      ri = fset!(ri, r[idx])
      hi = fset!(hi, h[idx])
      t  = fabs!(t, ri)
      i  = (transf && t < 1) || iszero(ri)

      if i
        # Transform variables when (transf && |r| < 1) or r == 0:
        # (h, r) -> (r*h, 1/r)
        v  = fset!(v, prh[idx])
        hi = fmul!(hi, ri, hi)
        ri = fdiv!(ri, fl_1, ri)
      else
        v = fset!(v, ph[idx])
      end

      hh = fmul!(hh, hi, hi)
      p  = fmul!(p, ri, ri)
      p  = fadd!(p, p, 1)
      p  = fdiv!(p, fl_1, p) # p = 1 / (1 + ri^2)

      # Initialize k = 0 recurrence terms (b, a), guarding against underflow
      # when |ri| is huge
      if iszero(p)
        b = fset!(b, fl_0)
        a = fset!(a, fl_0)
      else
        u = fset!(u, sqrt(p))
        t = fdiv!(t, hh, p)
        t = fmul!(t, t, 0.5)
        t = fneg!(t, t)
        b = fset!(b, exp(t))
        b = fmul!(b, b, u)
        b = fdiv!(b, b, fl_2pi) # b = sqrt(p) * exp(-hh / (2 * p)) / fl_2pi

        t = fabs!(t, hi)
        t = fdiv!(t, t, u)
        t = fneg!(t, t)
        a = fset!(a, norm_cdf(t, sqrt_2))
        t = fabs!(t, hi)
        a = fmul!(a, a, t)
        a = fdiv!(a, a, sqrt_2pi)
        # a = -abs(hi) * norm_cdf(-abs(hi) / sqrt(p), sqrt_2) / sqrt_2pi + b 
        a = fsub!(a, b, a)
      end
      z = fset!(z, a) # Initialize series sum with the k = 0 term
     
      k = 0   
      while k < max_iter
        k += 1
        two_k    = 2 * k
        two_k_m1 = two_k - 1

        # Advance coupled recurrence terms b and a
        b = fmul!(b, b, two_k_m1)
        b = fmul!(b, b, two_k_m1)
        b = fmul!(b, b, p)    
        b = fdiv!(b, b, two_k)
        b = fdiv!(b, b, two_k + 1) # b = (b * two_k_m1^2 * p) / (2k * (2k + 1))

        a = fneg!(a, a)
        a = fmul!(a, a, hh)
        a = fmul!(a, a, two_k_m1)
        a = fdiv!(a, a, two_k)
        a = fdiv!(a, a, two_k + 1)
        a = fadd!(a, a, b) # a = (-a * hh * (2k - 1)) / (2k * (2k + 1)) + b
 
        t = fset!(t, z)
        z = fadd!(z, z, a)
        if z == t # Stop once partial sums converge to working precision
          n[idx] = k
          break
        end     
      end
    
      # Reconstruct T(hi, ri) + 0.5 * Phi(hi) according to the sign of ri
      if ri > 0
        if v > 0.5
          t = fset!(t, fl_1)
          t = fmul!(t, t, 0.5)
        else
          t = fset!(t, v)
        end
        z = fsub!(z, t, z) # z = min(v, 0.5) - z
      elseif ri < 0
        if v < 0.5
          t = fset!(t, fl_0)
        else
          t = fsub!(t, v, 0.5)
        end
        z = fadd!(z, t, z) # z = max(0, v - 0.5) + z
      end

      t = fset!(t, ph[idx])
      if i
        # Complete the reciprocal transformation
        u = fsub!(u, 1, t)
        u = fmul!(u, u, v)
        u = fadd!(u, t, u)
        v = fsub!(v, 1, sgn(ri, fl_1, fl_m1))
        v = fmul!(v, v, 0.25)
        u = fsub!(u, u, v)
        # z = t + (1 - t) * v - (1 - sgn(ri, fl_1, fl_m1)) * 0.25 - z
        z = fsub!(z, u, z)
      end

      # Subtract final 0.5 * Phi(h) offset to obtain T(h, r)
      t = fmul!(t, t, 0.5)
      z = fsub!(z, z, t)
      fstore!(s, idx, z)
    end
  end

  return s, n
end
