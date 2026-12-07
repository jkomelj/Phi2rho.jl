using Test
using Phi2rho
using DoubleFloats

@testset "Phi2rho.jl" begin
  # 1. Owen's T function: consistency across all three algorithms
  t_m = owent(2.0, 0.5; fun = :mowent)
  t_t = owent(2.0, 0.5; fun = :towent)
  t_v = owent(2.0, 0.5; fun = :vowent)
  @test t_m ≈ t_t atol = 1e-15
  @test t_m ≈ t_v atol = 1e-15
  @test owent(2.0, 0.5) ≈ t_m atol = 1e-15

  # Vector arguments (examples from R documentation)
  rho = 0.6
  a = rho / sqrt(1 - rho^2)
  @test owent(0.3, a) ≈ owent(0.3, a; fun = :towent) atol = 1e-15

  v1 = owent([-1.0, 0.5, 4.0], a; fun = :vowent)
  v2 = owent([-1.0, 0.5, 4.0], a; fun = :mowent)
  @test length(v1) == 3
  @test v1 ≈ v2 atol = 1e-15

  v3 = owent(2.0, [-1.0, -0.5, 0.0, 0.5, 1.0]; fun = :vowent)
  @test length(v3) == 5
  @test v3[3] == 0.0

  # 2. Bivariate normal integral Phi2xy
  p_m = Phi2xy(2.0, 1.3, 0.5; fun = :mowent)
  p_t = Phi2xy(2.0, 1.3, 0.5; fun = :towent)
  p_v = Phi2xy(2.0, 1.3, 0.5; fun = :vowent)
  @test p_m ≈ p_t atol = 1e-15
  @test p_m ≈ p_v atol = 1e-15
  @test Phi2xy(2.0, 1.3, 0.5) ≈ p_m atol = 1e-15

  @test Phi2xy(-2.0, 0.5, -0.3; fun = :towent) ≈ Phi2xy(-2.0, 0.5, -0.3) atol = 1e-15

  pv1 = Phi2xy([1.0, 2.0, -1.5], [-1.0, 1.0, 2.3], 0.5; fun = :vowent)
  pv2 = Phi2xy([1.0, 2.0, -1.5], [-1.0, 1.0, 2.3], 0.5; fun = :mowent)
  @test length(pv1) == 3
  @test pv1 ≈ pv2 atol = 1e-15

  # 3. High precision: Double64 (106-bit) and BigFloat (256-bit)
  t_d64 = owent(Double64(2.0), Double64(0.5))
  t_bf = setprecision(BigFloat, 256) do
      owent(BigFloat("2.0"), BigFloat("0.5"))
  end
  @test Float64(t_d64) ≈ t_m atol = 1e-15
  @test abs(BigFloat(t_d64) - t_bf) < BigFloat("1e-30")

  p_d64 = Phi2xy(Double64(2.0), Double64(1.3), Double64(0.5))
  p_bf = setprecision(BigFloat, 256) do
      Phi2xy(BigFloat("2.0"), BigFloat("1.3"), BigFloat("0.5"))
  end
  @test abs(BigFloat(p_d64) - p_bf) < BigFloat("1e-30")
end
