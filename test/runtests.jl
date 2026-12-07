using Test
using Phi2rho
using DoubleFloats

@testset "Phi2rho.jl" begin
  # 1. Owen's T function: consistency across all three algorithms
  res_m = owent(2.0, 0.5; fun = :mowent)
  res_t = owent(2.0, 0.5; fun = :towent)
  res_v = owent(2.0, 0.5; fun = :vowent)

  t_m, it_m = res_m
  t_t, it_t = res_t
  t_v, it_v = res_v

  @test t_m ≈ t_t atol = 1e-15
  @test t_m ≈ t_v atol = 1e-15
  @test owent(2.0, 0.5)[1] ≈ t_m atol = 1e-15
  @test all(>(0), it_m) && all(>(0), it_t) && all(>(0), it_v)

  # Vector arguments (examples from R documentation)
  rho = 0.6
  a = rho / sqrt(1 - rho^2)
  @test owent(0.3, a)[1] ≈ owent(0.3, a; fun = :towent)[1] atol = 1e-15

  v1 = owent([-1.0, 0.5, 4.0], a; fun = :vowent)[1]
  v2 = owent([-1.0, 0.5, 4.0], a; fun = :mowent)[1]
  @test length(v1) == 3
  @test v1 ≈ v2 atol = 1e-15

  v3 = owent(2.0, [-1.0, -0.5, 0.0, 0.5, 1.0]; fun = :vowent)[1]
  @test length(v3) == 5
  @test v3[3] == 0.0

  # 2. Bivariate normal integral Phi2xy
  p_m = Phi2xy(2.0, 1.3, 0.5; fun = :mowent)[1]
  p_t = Phi2xy(2.0, 1.3, 0.5; fun = :towent)[1]
  p_v = Phi2xy(2.0, 1.3, 0.5; fun = :vowent)[1]
  @test p_m ≈ p_t atol = 1e-15
  @test p_m ≈ p_v atol = 1e-15
  @test Phi2xy(2.0, 1.3, 0.5)[1] ≈ p_m atol = 1e-15

  @test Phi2xy(-2.0, 0.5, -0.3; fun = :towent)[1] ≈ Phi2xy(-2.0, 0.5, -0.3)[1] atol = 1e-15

  pv1 = Phi2xy([1.0, 2.0, -1.5], [-1.0, 1.0, 2.3], 0.5; fun = :vowent)[1]
  pv2 = Phi2xy([1.0, 2.0, -1.5], [-1.0, 1.0, 2.3], 0.5; fun = :mowent)[1]
  @test length(pv1) == 3
  @test pv1 ≈ pv2 atol = 1e-15

  # 3. High precision: Double64 (106-bit) and BigFloat (256-bit)
  t_d64 = owent(Double64("2.0"), Double64("0.5"))[1]
  t_bf = setprecision(BigFloat, 256) do
    owent(BigFloat("2.0"), BigFloat("0.5"))[1]
  end
  @test Float64(t_d64[1]) ≈ t_m[1] atol = 1e-15
  @test abs(BigFloat(t_d64[1]) - t_bf[1]) < BigFloat("1e-30")

  p_d64 = Phi2xy(Double64("2.0"), Double64("1.3"), Double64("0.5"))[1]
  p_bf = setprecision(BigFloat, 256) do
    Phi2xy(BigFloat("2.0"), BigFloat("1.3"), BigFloat("0.5"))[1]
  end
  @test abs(BigFloat(p_d64[1]) - p_bf[1]) < BigFloat("1e-30")
end
