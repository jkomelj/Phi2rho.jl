High-precision computation of Owen's $T$ function and the bivariate normal integral in Julia.

This package is a native Julia port of the CRAN R package **Phi2rho 1.1.0**. Rather than a literal one-to-one vectorized translation, the algorithms have been redesigned and optimized specifically for Julia—leveraging scalar loops, type stability, and direct support for `Double64` (106-bit) and native `BigFloat` (MPFR) arithmetic without wrapper overhead, yielding significant speedups while maintaining full accuracy.

## Quick Start

```julia
using Phi2rho

# Owen's T function (returns a tuple of values and iteration counts)
t_val, iters = owent(2.0, 0.5; fun = :mowent)

# Bivariate normal integral
p_val, iters = Phi2xy(2.0, 1.3, 0.5; fun = :mowent)
```

## Documentation & References

For detailed mathematical background, algorithm descriptions, and parameter definitions, please refer to the **Reference manual** (`Phi2rho.pdf` / `Phi2rho.html`) on the official CRAN package page:
* [Phi2rho on CRAN](https://cran.r-project.org/package=Phi2rho) *(note: while the formal syntax follows Julia conventions—such as keyword arguments, lowercase booleans `true`/`false`, and Symbols `:mowent`, `:towent`, `:vowent`—all parameter names, defaults, and underlying algorithms are identical to the R version)*.

Methodology reference:
* Komelj, J. (2023): The Bivariate Normal Integral via Owen's \(T\) Function as a Modified Euler's Arctangent Series, *American Journal of Computational Mathematics*, **13**, 4, 476–504, doi:[10.4236/ajcm.2023.134026](https://doi.org/10.4236/ajcm.2023.134026), or the revised postprint version (2026) with corrected contents, improved typography, and details on the Julia implementation at doi:[10.48550/arXiv.2312.00011](https://doi.org/10.48550/arXiv.2312.00011).