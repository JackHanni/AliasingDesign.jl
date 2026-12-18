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

    @testset "multi-start (nstarts)" begin
        n = 7
        pool = collect(range(-1, 1; length = 31))
        @test_throws ArgumentError optimal_design(prob, n; nstarts = 0)
        for (kw, label) in (((;), "continuous"), ((; candidates = pool, discrete = true), "discrete"))
            d0 = optimal_design(prob, n; noise = 0.01, kw...)
            d1 = optimal_design(prob, n; noise = 0.01, nstarts = 1, kw...)
            d6 = optimal_design(prob, n; noise = 0.01, nstarts = 6, kw...)
            d6b = optimal_design(prob, n; noise = 0.01, nstarts = 6, kw...)
            dk = optimal_design(prob, n; noise = 0.01, nstarts = 6, perturb_restarts = 2, kw...)
            @test d1.points == d0.points                      # default is the single relaxation start
            @test length(d6.costs) == 6 == length(d6.labels)
            @test d6.cost <= d1.cost + 1e-12                  # more starts never cost more
            @test d6.cost ≈ minimum(d6.costs)
            @test d6.cost ≈ expected_risk(prob, d6.points; noise = 0.01)
            @test d6.points == d6b.points                     # reproducible for a fixed seed
            @test dk.cost <= d6.cost + 1e-12                  # kicks only accept improvements
            @test length(d6.points) == n
            label == "discrete" && @test allunique(d6.points) && all(in(pool), d6.points)
        end
    end
end
