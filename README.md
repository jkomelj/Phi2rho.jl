[![version](https://juliahub.com)](https://juliahub.com)

High-precision computation of Owen's *T* function and the bivariate normal integral in Julia.

This package is a native Julia port of the CRAN R package **Phi2rho 1.1.0** (released initially as v0.1.0 in Julia while its native Julia API is being finalized). Rather than a literal one-to-one vectorized translation, the algorithms have been redesigned and optimized specifically for Julia—leveraging scalar loops, type stability, and direct support for `Double64` (106-bit) and native `BigFloat` (MPFR) arithmetic without wrapper overhead, yielding significant speedups while maintaining full accuracy.

## Quick Start

Both `owent` and `Phi2xy` accept scalars or vectors of the same numeric type (e.g., `Float64`, `Double64`, or `BigFloat`). All vector arguments must have matching lengths, while scalar arguments are replicated to match that length. Both functions return scalars when all inputs are scalars, and vectors otherwise:

```julia
using Phi2rho

# Owen's T function (scalar inputs -> scalar outputs)
t_val, iters = owent(2.0, 0.5; fun = :mowent)

# Bivariate normal integral (scalar inputs -> scalar outputs)
p_val, iters = Phi2xy(2.0, 1.3, 0.5; fun = :mowent)

# Vector inputs with scalar replication
p_vec, iters_vec = Phi2xy([2.0, 0.0], 1.3, [0.5, -0.3]; fun = :mowent)
```

## Documentation & References

For detailed mathematical background, algorithm descriptions, and parameter definitions, please refer to the **Reference manual** (`Phi2rho.pdf` / `Phi2rho.html`) on the official CRAN package page:
* [Phi2rho on CRAN](https://cran.r-project.org/package=Phi2rho) *(note: while the formal syntax follows Julia conventions—such as keyword arguments, lowercase booleans `true`/`false`, and Symbols `:mowent`, `:towent`, `:vowent`—all parameter names, defaults, and underlying algorithms are identical to the R version)*.

Methodology reference:
* Komelj, J. (2023): The Bivariate Normal Integral via Owen's *T* Function as a Modified Euler's Arctangent Series, *American Journal of Computational Mathematics*, **13**, 4, 476–504, doi:[10.4236/ajcm.2023.134026](https://doi.org/10.4236/ajcm.2023.134026), or the revised postprint version (2026) with corrected contents, improved typography, and details on the Julia implementation at doi:[10.48550/arXiv.2312.00011](https://doi.org/10.48550/arXiv.2312.00011). 