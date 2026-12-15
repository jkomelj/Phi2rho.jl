[![version](https://juliahub.com/docs*General/Phi2rho/stable/version.svg)](https://juliahub.com/ui/Packages/General/Phi2rho)
[![arXiv](https://img.shields.io/badge/arXiv-2312.00011-b31b1b.svg)](https://arxiv.org/abs/2312.00011)

# Phi2rho.jl

High-precision computation of Owen's *T* function and the bivariate normal integral in Julia.

This package is a native Julia port of the CRAN R package [**Phi2rho 1.1.0**](https://r-project.org) (released initially as `v0.1.0` in Julia while its native Julia API is being finalized). Rather than a literal one-to-one vectorized translation, the algorithms have been redesigned and optimized specifically for Julia—leveraging scalar loops, multi-threading, type stability, and direct support for `Double64` (106-bit) and native `BigFloat` (MPFR) arithmetic without wrapper overhead, yielding significant speedups while maintaining full accuracy. *(Previously, this Julia code was bundled directly inside the R package as an optional computational engine; now that `Phi2rho.jl` is registered as a standalone package, the bundled copy in the R package will be removed in its next update so that only a single version is maintained).*

## Installation

```julia
using Pkg
Pkg.add("Phi2rho")
```

## Quick Start

Both `owent` and `Phi2xy` accept scalars or vectors of the same numeric type (e.g., `Float64`, `Double64`, or `BigFloat`). All vector arguments must have matching lengths, while scalar arguments are replicated to match that length. Both functions return scalars when all inputs are scalars, and vectors otherwise:

```julia
using Phi2rho

# Owen's T function (scalar inputs -> scalar outputs)
t_val, iters = owent(2.0, 0.5; fun = :mowent)

# Bivariate normal integral (scalar inputs -> scalar outputs)
p_val, iters = Phi2xy(2.0, 1.3, 0.5; fun = :mowent)

# Vector inputs with scalar replication (multi-threaded)
p_vec, iters_vec = Phi2xy([2.0, 0.0], 1.3, [0.5, -0.3]; fun = :mowent)

# Arbitrary-precision evaluation with BigFloat
setprecision(BigFloat, 256) do
  t_hp, _ = owent(BigFloat("2.0"), BigFloat("0.5"); fun = :mowent)
  p_hp, _ = Phi2xy(BigFloat("2.0"), BigFloat("1.3"), BigFloat("0.9999"); fun = :mowent)
  println("Owen's T (256-bit): ", t_hp)
  println("Phi2     (256-bit): ", p_hp)
end
```

### 3D Surface Plots with `Plots.jl`

*(Note: `Phi2rho.jl` itself does not depend on any plotting libraries. `Plots.jl` is used below solely for visualization and will install a large number of dependencies if you do not already have it installed.)*

```julia
using Phi2rho
using Plots

# Owen's T function T(h, a)
h = range(-3, 3, length = 50)
a = range(-3, 3, length = 50)
z = permutedims(first.(owent.(h, a')));

p1 = surface(
  h, a, z,
  color = cgrad([:aliceblue, :lightskyblue]),
  colorbar = false, camera = (35, 25),
  xlabel = "h", ylabel = "a", zlabel = "T(h, a)"
)

# Bivariate normal CDF Phi2(x, y; 0.5)
x = range(-3, 3, length = 50)
y = range(-3, 3, length = 50)
z = permutedims(first.(Phi2xy.(x, y', 0.5)));

p2 = surface(
  x, y, z,
  color = cgrad([:aliceblue, :lightskyblue]),
  colorbar = false, camera = (35, 25),
  xlabel = "x", ylabel = "y", zlabel = "Phi2xy(x, y, 0.5)"
)

plot(p1, p2, layout = (1, 2), size = (900, 400))
```

## Documentation & References

For detailed mathematical background, algorithm descriptions, and parameter definitions, please refer to the **Reference manual** (`Phi2rho.pdf` / `Phi2rho.html`) on the official CRAN package page:
* [Phi2rho on CRAN](https://cran.r-project.org/package=Phi2rho) *(note: while the formal syntax follows Julia conventions—such as keyword arguments, lowercase booleans `true`/`false`, and Symbols `:mowent`, `:towent`, `:vowent`—all parameter names, defaults, and underlying algorithms are identical to the R version)*.

Methodology reference:
* Komelj, J. (2023): The Bivariate Normal Integral via Owen's *T* Function as a Modified Euler's Arctangent Series, *American Journal of Computational Mathematics*, **13**, 4, 476–504, doi:[10.4236/ajcm.2023.134026](https://doi.org/10.4236/ajcm.2023.134026), or the revised postprint version (2026) with corrected contents, improved typography, and details on the Julia implementation at doi:[10.48550/arXiv.2312.00011](https://doi.org/10.48550/arXiv.2312.00011). 
