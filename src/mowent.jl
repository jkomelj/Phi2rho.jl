raw"""
    mowent(h, r, ph, prh, atanExt, max_iter, cns)

Calculate Owen's function $T(h, r)$. 

This internal function is a port of the `mOwenT` function from the R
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
function mowent(h::AbstractVector{T}, r::AbstractVector{T},
                ph::AbstractVector{T}, prh::AbstractVector{T},
                atanExt::Bool, max_iter::Int, cns) where T <: AbstractFloat
  (; fl_1, fl_m1, fl_2pi) = cns
  
  len = length(h)
  s = Vector{T}(undef, len)
  n = fill(-1, len)

  # Pre-allocate mutable scratch variables per thread for zero-allocation BigFloat math
  nt = Threads.nthreads()
  scratch = [init_scratch(T, fl_1) for _ in 1:nt]

  # Static scheduling guarantees each thread safely owns its scratch[tid] buffer
  Threads.@threads :static for tid in 1:nt
    p, q, a, b, d, z, v, t, _, _ = scratch[tid]

    @inbounds for idx in tid:nt:len
      ri = r[idx]
      hi = h[idx]
    
      t = fmul!(t, ri, ri)
      i = t > 1
      t = fadd!(t, t, 1) # t = 1 + ri^2

      # Choose expansion parameter p < 0.5 based on whether |r| > 1 to ensure
      # fast convergence
      if i
        p = fset!(p, inv(t)) # p = 1 / (1 + ri^2)
      else
        p = fsub!(p, t, 1)
        p = fdiv!(p, p, t) # p = ri^2 / (1 + ri^2)
      end

      q = fmul!(q, hi, hi)
      q = fmul!(q, q, t)
      q = fmul!(q, q, 0.5) # q = (1 + ri^2) * hi^2 * 0.5

      a = fabs!(a, ri)
      t = fmul!(t, fl_2pi, t)
      a = fdiv!(a, a, t) # a = abs(ri) / (2 * pi * (1 + ri^2))

      # Initialize k = 0 exponential term (b) and Poisson partial sum (d)
      t = fneg!(t, q)
      b = fset!(b, exp(t)) # b = exp(-q)
      d = fset!(d, b)

      # Initialize series sum (z), using complementary form (1 - d) when atanExt is true
      if atanExt
        t = fsub!(t, 1, d)
        z = fmul!(z, a, t) # z = a * (1 - d)
      else
        z = fmul!(z, a, d) # z = a * d
      end

      k = 0
      while k < max_iter
        k += 1
        two_k = 2 * k

        # Advance a and b
        a = fmul!(a, a, two_k)
        a = fmul!(a, a, p)
        a = fdiv!(a, a, two_k + 1) # a = a * (2k / (2k + 1)) * p
        b = fmul!(b, b, q)
        b = fdiv!(b, b, k)         # b = b * (q / k)
      
        d = fadd!(d, d, b)
        v = fset!(v, z)

        if atanExt
          t = fsub!(t, 1, d)
          t = fmul!(t, a, t)
          z = fadd!(z, z, t) # z = z + a * (1 - d)
        else
          t = fmul!(t, a, d)
          z = fadd!(z, z, t) # z = z + a * d
        end

        if z <= v # Stop once monotonically increasing partial sums reach working precision
          n[idx] = k
          break
        end
      end

      if atanExt
        # Subtract series from atan(|r|)/(2*pi) (or atan(1/|r|)/(2*pi) when |r| > 1)
        t = fabs!(t, ri)
        t = fset!(t, atan(t))
        t = fdiv!(t, t, fl_2pi)
        if i
          t = fsub!(t, 0.25, t)
        end
        z = fsub!(z, t, z)
      end

      if ri < 0
        # Apply odd symmetry: T(h, -r) = -T(h, r)
        z = fneg!(z, z)
      end
      if i
        # Complete the reciprocal transformation for original |r| > 1
        t = fset!(t, ph[idx])
        v = fsub!(v, 0.5, t)
        v = fmul!(v, v, prh[idx])
        t = fmul!(t, t, 0.5)
        t = fadd!(t, t, v)
        v = fsub!(v, 1, sgn(ri, fl_1, fl_m1))
        v = fmul!(v, v, 0.25)
        t = fsub!(t, t, v)
        # z = t * 0.5 + prh[idx] * (0.5 - t) - (1 - sgn(ri, fl_1, fl_m1)) * 0.25 - z
        z = fsub!(z, t, z)
      end
      fstore!(s, idx, z)
    end
  end

  return s, n
end
