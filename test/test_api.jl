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
        for (kw, label) in (((;), "continuous"), ((; candidates = pool, discrete = true, relaxation = :fisher_rao), "discrete"))
            d0 = optimal_design(prob, n; noise = 0.01, kw...)
            d1 = optimal_design(prob, n; noise = 0.01, nstarts = 1, kw...)
            d6 = optimal_design(prob, n; noise = 0.01, nstarts = 6, kw...)
            d6b = optimal_design(prob, n; noise = 0.01, nstarts = 6, kw...)
            dk = optimal_design(prob, n; noise = 0.01, nstarts = 6, perturb_restarts = 2, kw...)
            dd = optimal_design(prob, n; noise = 0.01, nstarts = label == "discrete" ? 2 : 1, kw...)
            @test dd.points == d0.points                      # default: 1 start (continuous), 2 (pool)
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

    @testset "SCR2 relaxation (relaxation = :scr2)" begin
        pool = collect(range(-1, 1; length = 31))
        N, n = length(pool), 7
        for σ in (0.0, 0.05)
            c = σ == 0 ? Risk() : WithNoise(Risk(), σ^2 / n)
            sel = [2, 6, 11, 15, 20, 26, 30]
            v = zeros(N); v[sel] .= 1 / n
            r = scr2_cost(c, prob, pool, v, n; ridge = 0)          # vertex: exact finite-n cost
            @test r.κ ≈ 1 atol = 1e-10
            @test r.cost ≈ expected_risk(prob, pool[sel]; noise = σ) rtol = 1e-10
            w = AliasingDesign.project_capped(rand(Xoshiro(3), N) .+ 0.5, 1 / n)
            r = scr2_cost(c, prob, pool, w, n)
            @test isfinite(r.cost) && r.κ > 1
            d = randn(Xoshiro(4), N)
            fd = fd_directional(x -> scr2_cost(c, prob, pool, x, n; gradient = false).cost, w, d; h = 1e-7)
            @test sum(r.gradient .* d) ≈ fd rtol = 1e-5
        end
        @test_throws ArgumentError scr2_cost(Aliasing(), prob, pool, fill(1 / N, N), n)
        @test_throws ArgumentError optimal_design(prob, n; relaxation = :scr2)           # not a pool
        @test_throws ArgumentError optimal_design(prob, n; candidates = pool, discrete = true,
                                                  relaxation = :scr2, cost = :aliasing)
        @test_throws ArgumentError optimal_design(prob, n; candidates = pool, discrete = true,
                                                  relaxation = :other)
        rw = scr2_weights(Risk(), prob, pool, n)
        @test sum(rw.weights) ≈ 1 && all(<=(1 / n + 1e-12), rw.weights)
        @test rw.cost <= scr2_cost(Risk(), prob, pool, AliasingDesign.project_capped(fill(1 / N, N), 1 / n), n).cost
        for m in (5, 6, 7)                                     # n = p and just above, zero noise
            d0 = optimal_design(prob, m; candidates = pool, discrete = true, relaxation = :fisher_rao)
            d2 = optimal_design(prob, m; candidates = pool, discrete = true, relaxation = :scr2, nstarts = 1)
            @test d2.labels == ["scr2", "scr2-qr"]
            @test length(d2.points) == m && allunique(d2.points) && all(in(pool), d2.points)
            @test d2.cost ≈ expected_risk(prob, d2.points)
        end
        # A random-feature pool (p = 15, q = 25) at zero noise, n = p and n = 4p/3: SCR2 beats the
        # default start, which ties at uniform weights. (On the Legendre pool above it does not
        # always: at n = 7 it is 7 % worse.)
        F = randn(Xoshiro(2), 120, 40)
        rf = DesignProblem([let j = j; t -> F[t, j] end for j in 1:40]; p = 15,
                           prior = k -> 1 / k^2, predict = collect(1:120))
        for m in (15, 20)
            d0 = optimal_design(rf, m; candidates = 1:120, discrete = true, relaxation = :fisher_rao)
            d2 = optimal_design(rf, m; candidates = 1:120, discrete = true, relaxation = :scr2)
            @test d2.cost ≈ expected_risk(rf, d2.points)
            @test d2.cost < d0.cost
        end
        da = optimal_design(prob, 5; candidates = pool, discrete = true)              # default :auto
        @test da.labels == ["scr2", "scr2-qr", "natural"]            # pools: SCR2 + natural by default
        @test optimal_design(prob, 5; candidates = pool, discrete = true, cost = :aliasing).labels ==
              ["relaxation", "natural"]                                          # :auto falls back for :aliasing
        d3 = optimal_design(prob, 5; candidates = pool, discrete = true, relaxation = :scr2, nstarts = 3)
        @test d3.labels == ["scr2", "scr2-qr", "natural", "greedy"]
    end
end
