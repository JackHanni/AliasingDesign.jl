@testset "one-call API: optimal_design, expected_risk" begin
    basis = legendre_basis(10)
    grid = collect(range(-1, 1; length = 201))
    prob = DesignProblem(basis; nmodeled = 5, prior = k -> 1 / k^2, predict = grid)

    @testset "nmodeled keyword and the p alias" begin
        @test nmodeled(prob) == 5
        @test nmodeled(DesignProblem(basis; p = 5)) == 5
        @test_throws ArgumentError DesignProblem(basis)
        @test_throws ArgumentError DesignProblem(basis; nmodeled = 5, p = 5)
    end

    @testset "expected_risk matches cost" begin
        pts = collect(range(-1, 1; length = 7))
        @test expected_risk(prob, pts) ≈ cost(Risk(), prob, pts)
        @test expected_risk(prob, pts; noise = 0.1) ≈ cost(WithNoise(Risk(), 0.1^2 / 7), prob, pts)
        @test expected_risk(prob, pts; cost = :aliasing) ≈ cost(Aliasing(), prob, pts)
        @test_throws ArgumentError expected_risk(prob, pts; cost = :other)
    end

    @testset "continuous" begin
        n = 7
        d = optimal_design(prob, n; noise = 0.01)
        @test length(d.points) == n
        @test all(-1 .<= d.points .<= 1)
        @test d.cost ≈ expected_risk(prob, d.points; noise = 0.01)
        @test d.cost <= d.start_cost + 1e-12
        @test d.cost < expected_risk(prob, range(-1, 1; length = n); noise = 0.01)
    end

    @testset "discrete pool" begin
        pool = collect(range(-1, 1; length = 31))
        n = 7
        d = optimal_design(prob, n; noise = 0.01, candidates = pool, discrete = true)
        @test length(d.points) == n
        @test allunique(d.points)
        @test all(in(pool), d.points)
        @test d.cost <= d.start_cost + 1e-12
        @test d.cost ≈ expected_risk(prob, d.points; noise = 0.01)
    end
end
