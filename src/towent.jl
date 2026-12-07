raw"""
    towent(h, r, ph, prh, transf, max_iter, cns)

Calculate Owen's function $T(h, r)$. 

This internal function is a port of the `tOwenT` function from the R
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
function towent(h::AbstractVector{T}, r::AbstractVector{T},
                ph::AbstractVector{T}, prh::AbstractVector{T},
                transf::Bool, max_iter::Int, cns) where T <: AbstractFloat
  (; fl_0, fl_1, fl_m1, fl_2pi) = cns

  len = length(h)
  s = Vector{T}(undef, len)
  n = fill(-1, len)

  # Pre-allocate mutable scratch variables per thread for zero-allocation BigFloat math
  nt = Threads.nthreads()
  scratch = [init_scratch(T, fl_1) for _ in 1:nt]

  # Static scheduling guarantees each thread safely owns its scratch[tid] buffer
  Threads.@threads :static for tid in 1:nt
    hi, ri, he0, he1, p, q, z, u, v, t = scratch[tid]

    @inbounds for idx in tid:nt:len
      ri = fset!(ri, r[idx])
      hi = fset!(hi, h[idx])
      t  = fabs!(t, ri)
      i  = transf && t > 1

      if i
        # Transform variables for |r| > 1 to ensure series convergence:
        # (h, r) -> (r*h, 1/r)
        hi = fmul!(hi, ri, hi)
        ri = fdiv!(ri, fl_1, ri)
      end

      # Initialize probabilist's Hermite polynomials: He_0(h) = 1, He_1(h) = h
      he0 = fset!(he0, fl_1)
      he1 = fset!(he1, hi)

      p = fmul!(p, ri, ri)
      t = fadd!(t, p, 1)
      p = fdiv!(p, p, t) # p = r^2 / (1 + ri^2)

      q = fmul!(q, hi, hi)
      q = fmul!(q, q, 0.5)
      q = fneg!(q, q)
      q = fset!(q, exp(q))
      t = fset!(t, sqrt(p))
      q = fmul!(q, q, t)
      q = fdiv!(q, q, fl_2pi) # q = sqrt(p) * exp(-hi^2 * 0.5) / fl_2pi

      # Initialize series sum (z) with the k = 0 term and track previous
      # partial sum (v)
      z = fset!(z, q)
      v = fset!(v, fl_0)

      k = 0
      while k < max_iter
        k += 1
        two_k = 2 * k

        # Advance Hermite polynomials by 2 degrees and divide by 2k each step
        # (maintaining He_n / (2k)!! to prevent overflow) 
        he0 = fmul!(he0, he0, two_k - 1)
        t   = fmul!(t, hi, he1)
        he0 = fsub!(he0, t, he0) # he0 = hi * he1 - (two_k - 1) * he0

        he1 = fmul!(he1, he1, two_k)
        t   = fmul!(t, hi, he0)
        he1 = fsub!(he1, t, he1) # he1 = hi * he0 - two_k * he1
      
        he0 = fdiv!(he0, he0, two_k)      
        he1 = fdiv!(he1, he1, two_k)    
      
        q = fmul!(q, q, p)
        q = fneg!(q, q) # q = -q * p

        u = fset!(u, z)
        t = fmul!(t, he0, q)
        t = fdiv!(t, t, two_k + 1)
        z = fadd!(z, z, t) # z = z + he0 * q / (two_k + 1)

        if z == u && u == v # Stop once partial sums converge to working precision
          n[idx] = k
          break
        end
        v = fset!(v, u)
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
