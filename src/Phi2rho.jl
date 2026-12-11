module Phi2rho

using Printf

using StatsFuns
using SpecialFunctions

# See https://juliamath.github.io/DoubleFloats.jl/stable/special/
# Actual precision is supposed to be 104 bits (4.9e-32)
using DoubleFloats

# I also tested the MultiFloats library using the Float64x4 
# and Float64x8 types, as well as the ArbNumerics library 
# with the ArbFloat type. However, in direct comparisons 
# of calculations for 2 million data points with 128-bit 
# precision, computing with BigFloat demonstrated better 
# performance.

# Global default settings for series convergence and warnings
const MAX_ITER = Ref{Int}(5000)
const SILENT   = Ref{Bool}(false)

"""
    set_max_iter(n::Int)

Set the maximum number of iterations allowed in the series recursion
for `owent` and `Phi2xy` (defaults to `5000`).
"""
set_max_iter(n::Int) = (MAX_ITER[] = n)

"""
    set_silent(b::Bool)

Enable or disable warning messages, such as convergence warnings
when the maximum number of iterations is reached (defaults to `false`).
Even when warnings are suppressed, non-convergence can still be detected
by checking whether the returned iteration count is `-1` for each
individual component.
"""
set_silent(b::Bool) = (SILENT[] = b)

# Direct bindings to MPFR C library for in-place BigFloat arithmetic
const MPFR_LIB = Base.MPFR.libmpfr
const MPFR_RND = Base.MPFR.MPFRRoundingMode

export owent, Phi2xy, set_max_iter, set_silent

# Ensure runtime defaults are properly initialized when loading precompiled module
function __init__()
  MAX_ITER[] = 5000
  SILENT[]   = false
end

# Precompute mathematical constants in target floating-point type T
@inline function init_constants(::Type{T}) where {T}
  fl_0     = zero(T)
  fl_1     = one(T)
  fl_m1    = -fl_1
  sqrt_2   = sqrt(T(2))
  fl_2pi   = 2 * T(pi)
  sqrt_2pi = sqrt(fl_2pi)
  return (; fl_0, fl_1, fl_m1, sqrt_2, fl_2pi, sqrt_2pi)
end

# Unified in-place arithmetic helpers (zero overhead for Float64/Double64,
# zero allocations for BigFloat)
@inline fset!(x, y)      = y
@inline fadd!(x, a, b)   = a + b
@inline fsub!(x, a, b)   = a - b
@inline fmul!(x, a, b)   = a * b
@inline fdiv!(x, a, b)   = a / b
@inline fneg!(x, a)      = -a
@inline fabs!(x, a)      = abs(a)
@inline fstore!(s, i, z) = (@inbounds s[i] = z)

# MPFR specializations mutating the first argument `x` in place to eliminate GC pressure
@inline function fset!(x::BigFloat, y::BigFloat)
  ccall((:mpfr_set, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, MPFR_RND),
        x, y, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fadd!(x::BigFloat, a::BigFloat, b::BigFloat)
  ccall((:mpfr_add, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat},
        Ref{BigFloat}, MPFR_RND), x, a, b, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fadd!(x::BigFloat, a::BigFloat, b::Int)
  ccall((:mpfr_add_si, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, Clong,
        MPFR_RND), x, a, Clong(b), Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fadd!(x::BigFloat, a::BigFloat, b::Float64)
  ccall((:mpfr_add_d, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, Cdouble,
        MPFR_RND), x, a, b, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fsub!(x::BigFloat, a::BigFloat, b::BigFloat)
  ccall((:mpfr_sub, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat},
        Ref{BigFloat}, MPFR_RND), x, a, b, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fsub!(x::BigFloat, a::BigFloat, b::Int)
  ccall((:mpfr_sub_si, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, Clong,
        MPFR_RND), x, a, Clong(b), Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fsub!(x::BigFloat, a::Int, b::BigFloat)
  ccall((:mpfr_si_sub, MPFR_LIB), Int32, (Ref{BigFloat}, Clong, Ref{BigFloat},
        MPFR_RND), x, Clong(a), b, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fsub!(x::BigFloat, a::Float64, b::BigFloat)
  ccall((:mpfr_d_sub, MPFR_LIB), Int32, (Ref{BigFloat}, Cdouble, Ref{BigFloat},
        MPFR_RND), x, a, b, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fmul!(x::BigFloat, a::BigFloat, b::BigFloat)
  ccall((:mpfr_mul, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, 
        MPFR_RND), x, a, b, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fmul!(x::BigFloat, a::BigFloat, b::Int)
  ccall((:mpfr_mul_si, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, Clong,
        MPFR_RND), x, a, Clong(b), Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fmul!(x::BigFloat, a::BigFloat, b::Float64)
  ccall((:mpfr_mul_d, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, Cdouble,
        MPFR_RND), x, a, b, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fdiv!(x::BigFloat, a::BigFloat, b::BigFloat)
  ccall((:mpfr_div, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, 
        MPFR_RND), x, a, b, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fdiv!(x::BigFloat, a::BigFloat, b::Int)
  ccall((:mpfr_div_si, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, Clong,
        MPFR_RND), x, a, Clong(b), Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fdiv!(x::BigFloat, a::BigFloat, b::Float64)
  ccall((:mpfr_div_d, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, Cdouble,
        MPFR_RND), x, a, b, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fneg!(x::BigFloat, a::BigFloat)
  ccall((:mpfr_neg, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, MPFR_RND),
        x, a, Base.MPFR.ROUNDING_MODE[])
  return x
end

@inline function fabs!(x::BigFloat, a::BigFloat)
  ccall((:mpfr_abs, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, MPFR_RND),
        x, a, Base.MPFR.ROUNDING_MODE[])
  return x
end

# Allocate an independent BigFloat copy when storing into output array `s`
# so subsequent scratch mutations do not overwrite previously stored results
@inline function fstore!(s::Vector{BigFloat}, i, z::BigFloat)
  res = BigFloat(; precision = precision(z))
  ccall((:mpfr_set, MPFR_LIB), Int32, (Ref{BigFloat}, Ref{BigFloat}, MPFR_RND),
        res, z, Base.MPFR.ROUNDING_MODE[])
  @inbounds s[i] = res
end

# Propagate BigFloat precision to all worker threads (precision is
# task/thread-local in Julia)
function set_all_threads_precision!(prec::Int)
  setprecision(BigFloat, prec)
  nt = Threads.nthreads()
  Threads.@threads :static for _ in 1:nt
    setprecision(BigFloat, prec)
  end
  return nothing
end

# Allocate a 10-element tuple of per-thread scratch variables
@inline function init_scratch(::Type{T}, ::T) where {T}
  z = zero(T)
  return (z, z, z, z, z, z, z, z, z, z)
end

@inline function init_scratch(::Type{BigFloat}, fl_1::BigFloat)
  p = precision(fl_1)
  return setprecision(BigFloat, p) do
    return (BigFloat(), BigFloat(), BigFloat(), BigFloat(), BigFloat(),
            BigFloat(), BigFloat(), BigFloat(), BigFloat(), BigFloat())
  end
end

# Two-valued sign helper returning +1 for v >= 0 and -1 for v < 0
@inline sgn(v::T, fl_1::T, fl_m1::T) where {T} = ifelse(v >= 0, fl_1, fl_m1)

# Standard normal CDF Phi(x); branches at x >= 0 for Double64/BigFloat to
# prevent catastrophic cancellation in the far left tail via erfc
@inline norm_cdf(x::Float64, ::Float64) = StatsFuns.normcdf(x)

@inline function norm_cdf(x::Double64, sqrt_2::Double64)
  if x >= 0
    return 0.5 * (1 + SpecialFunctions.erf(x / sqrt_2))
  else
    return 0.5 * SpecialFunctions.erfc(-x / sqrt_2)
  end
end

@inline function norm_cdf(x::BigFloat, sqrt_2::BigFloat)
  if x >= 0
    return 0.5 * (1 + SpecialFunctions.erf(x / sqrt_2))
  else
    return 0.5 * SpecialFunctions.erfc(-x / sqrt_2)
  end
end

# Compute Owen's slope parameter r_x = (y - rho * x) / (x * sqrt(1 - rho^2))
# with explicit sign preservation when x == 0
@inline function frx(x::T, y::T, rho::T, fl_1::T, fl_m1::T) where {T}
  num = y - rho * x
  val = num / (x * sqrt((1 - rho) * (1 + rho)))
  return abs(val) * sgn(num, fl_1, fl_m1) * sgn(x, fl_1, fl_m1)
end

# Precompute Phi(r * x) only when the selected worker algorithm needs it
# for the reciprocal transformation (1/r, r*x)
@inline function fprx(r::T, x::T, fun::Symbol, opt::Bool, fl_0::T, sqrt_2::T) where {T}
  j = if fun === :mowent
    abs(r) > 1
  elseif fun === :towent
    opt && abs(r) > 1
  else # :vowent
    (opt && abs(r) < 1) || iszero(r)
  end
  return j ? norm_cdf(r * x, sqrt_2) : fl_0
end

# Load argument validation, worker algorithms, owent and bivariate normal,
# and R bridge
include("chkargs1.jl")
include("chkargs2.jl")
include("mowent.jl")
include("towent.jl")
include("vowent.jl")
include("owent.jl")
include("Phi2xy.jl")
include("bridge.jl")

end
