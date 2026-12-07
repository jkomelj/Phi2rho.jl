raw"""
    bridge(fun_name, h_in, r_in, rho_in, opt, n, prec_bits, double64, 
           max_iter, silent, main_name, out_path="")

Internal entry point bridging R (e.g., via JuliaConnectoR / Rmpfr) and Julia.

Deserializes arbitrary-precision inputs passed either directly in memory (as native
vectors or hex/decimal strings) or via binary limb files, dispatches the computation
to `owent` or `Phi2xy` at the requested working precision (`Float64`, `Double64`, or
`BigFloat`), and serializes high-precision results back as hexadecimal float strings.
"""
function bridge(fun_name::String, h_in, r_in, rho_in, opt::Bool,
                n::Int, prec_bits::Int, double64::Bool, max_iter::Int,
                silent::Bool, main_name::String, out_path::String = "")
  # Reconstruct BigFloat values from raw binary Rmpfr limbs (sign, 32-bit
  # mantissa limbs, exponent)
  function read_data(path::String, n::Int64, prec::Int64)
    setprecision(BigFloat, prec)
    limbs_per_num = ceil(Int, prec / 32)
    res = Vector{BigFloat}(undef, n)   
    open(path, "r") do io
      sgns = read!(io, Vector{Int32}(undef, n))   
      mnts = read!(io, Vector{Int32}(undef, n * limbs_per_num))   
      exps = read!(io, Vector{Int32}(undef, n))
      for i in 1:n
        idx_start = (i - 1) * limbs_per_num + 1
        idx_end = i * limbs_per_num
        # Assemble multi-limb mantissa from most significant to least
        # significant 32-bit word
        mantissa_big = BigInt(0)
        for j in idx_end:-1:idx_start
          mantissa_big = (mantissa_big << 32) + reinterpret(UInt32, mnts[j])
        end       
        # Normalize mantissa to [0.5, 1) and apply base-2 exponent and sign
        actual_exp = exps[i] - (limbs_per_num * 32)
        x = BigFloat(mantissa_big) * ldexp(BigFloat(1), actual_exp)
        kind_val = sgns[i] == 0 ? 1 : sgns[i]
        res[i] = kind_val < 0 ? -x : x
      end
    end
    return T.(res)
  end

  # Select target floating-point type and working precision based on requested
  # bit precision
  fun = Symbol(fun_name)
  if prec_bits <= 53
    T = Float64
    prec_work = 53
  elseif 54 <= prec_bits <= 106
    if double64
      T = Double64
      prec_work = 106
    else
      T = BigFloat
      prec_work = prec_bits
    end
  else
    T = BigFloat
    prec_work = prec_bits
  end
  setprecision(BigFloat, prec_work)

  # Deserialize inputs either from binary limb files or from in-memory vectors/strings
  parse_vec(raw) = T === Float64 ? parse.(Float64, raw) : T.(parse.(BigFloat, raw))
  if out_path != "" # Arguments are passed via files exclusively for BigFloat
    h   = read_data(h_in, n, prec_bits)
    r   = read_data(r_in, n, prec_bits)
    rho = !isnothing(rho_in) ? read_data(rho_in, n, prec_bits) : T[]
    if prec_work != prec_bits
      setprecision(BigFloat, prec_work) # Restore working precision
    end
  else
    h_raw = h_in isa AbstractVector ? h_in : [h_in]
    r_raw = r_in isa AbstractVector ? r_in : [r_in]
    if isnothing(rho_in)
      rho = T[]
    else
      rho_raw = rho_in isa AbstractVector ? rho_in : [rho_in]
      rho = prec_bits === -1 ? rho_raw : parse_vec(rho_raw)
    end
    if prec_bits === -1
      # Native Float64 inputs passed directly from R without string serialization
      h = h_raw
      r = r_raw   
    else
      # MPFR numbers with a precision of at most 53 can also be
      # passed here, which are otherwise treated as Float64
      h = parse_vec(h_raw)
      r = parse_vec(r_raw)
    end
  end

  # Dispatch calculation to the requested top-level function
  if main_name == "owent"
    s, niter = owent(h, r; opt = opt, fun = fun,
                     max_iter = max_iter, silent = silent)
  else
    s, niter = Phi2xy(h, r, rho; opt = opt, fun = fun,
                      max_iter = max_iter, silent = silent)
  end

  # Return Float64 results directly, or serialize extended-precision values
  # as hex floats (%a)
  z = s isa AbstractVector ? s : [s]
  if T === Float64
    return Vector{Float64}(z), niter
  else
    setprecision(BigFloat, prec_bits)
    to_bf(val) = T !== Double64 ? val :
                 isfinite(val) ? BigFloat(val) : BigFloat(val.hi)
    if out_path != ""     
      open(out_path, "w") do io
        for val in z
          @printf(io, "%a\n", to_bf(val))
        end
      end
      return ["OK"], niter
    else
      z_str::Vector{String} = [@sprintf("%a", to_bf(val)) for val in z]
      return z_str, niter
    end
  end
end
