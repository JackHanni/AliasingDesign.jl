# SCR2: a self-consistent finite-n relaxation for discrete pools (an alternative step 1–2).
#
# The weights w on the pool are read as Poisson inclusion probabilities π_t = n w_t; the fit is
# unweighted least squares on the sampled set, with Gram matrix Ĝ = (1/n) Σ δ_t φ_t φ_tᵀ, E Ĝ = G_w.
# The relaxed cost S_∞(w) (`Risk` at the density w, B = I) misses the sampling variance of Ĝ.
#
# First order (SCR1): the variance of the fit around its weighted limit,
#   V₁(w) = (1/n) Σ_t w_t (1 − π_t) ρ²_t h_t + σ²/n tr(G_P G_w⁻¹),
# with ρ²_t the prior-expected residual of the weighted fit at pool point t and
# h_t = φ_tᵀ G_w⁻¹ G_P G_w⁻¹ φ_t.
# Second order (SCR2): E[Ĝ⁻¹] by its deterministic equivalent G̃ = Σ_t c_t φ_t φ_tᵀ, the fixed point
#   c_t = w_t / (1 + (1 − π_t) ℓ̃_t),   ℓ̃_t = φ_tᵀ G̃⁻¹ φ_t / n,
# and the variance inflated by κ(w) = tr(G_P G̃⁻¹) / tr(G_P G_w⁻¹):
#   S₂(w) = S_∞(w) + κ(w) V₁(w).
# At a vertex (w = 1/n on n points, π ∈ {0, 1}) V₁ is the noise term only and κ = 1, so S₂ is the
# exact finite-n cost there. For iid sampling with uniform leverage κ = n/(n − p): S₂ diverges at the
# n = p spike, as the true expected risk does. No fixed point (κ → ∞) gives S₂ = ∞. The gradient
# differentiates through the fixed point (adjoint solve, matrix-free).

# The pool and prediction quantities SCR2 needs, built once: modeled features X (N × p), unmodeled
# features scaled by Σ_𝒰^{1/2} (N × q), the top r rows of R_𝒫 (see `prediction_matrices`), G_𝒫 and
# the fixed part of the risk.
function scr2_setup(c::DesignCost, prob::DesignProblem, pool, n::Integer)
    noise2 = scr2_noise2(c, n)
    (M_TM, M_TU) = design_matrices(prob, pool)
    (R_PM, R_PU) = prediction_matrices(prob)
    p, r = prob.p, size(R_PM, 1)
    d_U = sqrt.(prob.prior[p+1:end])
    RM = Matrix(R_PM)
    return (; X = Matrix{Float64}(M_TM), Fs = M_TU .* d_U', RM, RU = R_PU[1:r, :] .* d_U',
            GP = RM' * RM ./ prob.n_P, n_P = prob.n_P, fixed = risk_fixed_sqnorm(prob),
            noise2, n = Int(n))
end

# σ² of the label noise (WithNoise stores τ = σ²/n). Only the Frobenius risk is supported.
scr2_noise2(::Risk{Frobenius}, n) = 0.0
scr2_noise2(c::WithNoise{Risk{Frobenius}}, n) = c.τ * n
scr2_noise2(c, n) = throw(ArgumentError(
    "SCR2 supports Risk() and WithNoise(Risk(), τ) (Frobenius norm), got $c"))

# First order: (S₁, ∇S₁, S_∞, ∇S_∞, Cholesky factor of G_w + ridge, its ridge, Z = X G_w⁻¹, T = tr(G_𝒫 G_w⁻¹)).
function scr1_eval(s, w; grad = true, ridge = 1e-10)
    X, Fs, GP, n = s.X, s.Fs, s.GP, s.n
    N, p = size(X)
    fail = (Inf, fill(NaN, N), Inf, fill(NaN, N), nothing, 0.0, nothing, Inf)
    G = Symmetric(X' * (X .* w))
    rg = ridge * tr(G) / p
    Ch = cholesky(Symmetric(G + rg * I); check = false)
    issuccess(Ch) || return fail
    Z = X / Ch                                   # rows (G⁻¹ φ_t)ᵀ
    A = (Z .* w)' * Fs                           # weighted aliasing operator, prior-scaled (p × q)
    E = Fs .- X * A                              # residuals at the pool points
    D = s.RU .- s.RM * A                         # residuals at the prediction points (compressed)
    Sinf = sum(abs2, D) / s.n_P + s.fixed
    ρ2 = vec(sum(abs2, E; dims = 2))
    ZG = Z * GP
    h = vec(sum(ZG .* Z; dims = 2))
    a = w .* (1 .- n .* w)
    T = tr(Ch \ GP)
    S = Sinf + s.noise2 / n * T + sum(a .* ρ2 .* h) / n
    grad || return (S, Float64[], Sinf, Float64[], Ch, rg, Z, T)
    gS = -(2 / s.n_P) .* vec(sum((E * (s.RM' * D)') .* Z; dims = 2))
    Mm = Z' * (Z .* (a .* ρ2))
    XbE = X' * (E .* (a .* h))
    gC = ((1 .- 2n .* w) .* ρ2 .* h .- 2 .* vec(sum((X * (Mm * GP)) .* Z; dims = 2)) .-
          2 .* vec(sum((E * XbE') .* Z; dims = 2))) ./ n
    gN = -(s.noise2 / n) .* h
    return (S, gS .+ gC .+ gN, Sinf, gS, Ch, rg, Z, T)
end

# Second order: (S₂, ∇S₂, S_∞, κ); (Inf, NaN, Inf, Inf) where there is no fixed point.
function scr2_eval(s, w; grad = true, ridge = 1e-10, maxfp = 3000, κmax = 1e6)
    X, GP, n = s.X, s.GP, s.n
    N = size(X, 1)
    fail = (Inf, fill(NaN, N), Inf, Inf)
    S1, g1, Sinf, gSinf, Ch, rg, Z, T = scr1_eval(s, w; grad, ridge)
    isfinite(S1) || return fail
    q = 1 .- n .* w
    c, κ, conv = copy(w), 1.0, false
    for _ in 1:maxfp
        Cht = cholesky(Symmetric(X' * (X .* c) + rg * I); check = false)
        issuccess(Cht) || return fail
        ℓ = vec(sum((X / Cht) .* X; dims = 2)) ./ n
        κn = tr(Cht \ GP) / T
        (κn > κmax || !isfinite(κn)) && return fail
        cn = w ./ (1 .+ q .* ℓ)
        d = maximum(abs, cn .- c) / maximum(w)
        c = cn
        if abs(κn - κ) <= 1e-11 * κn && d < 1e-11
            conv = true
            break
        end
        κ = κn
    end
    conv || return fail
    Cht = cholesky(Symmetric(X' * (X .* c) + rg * I))
    Zt = X / Cht
    ℓ = vec(sum(Zt .* X; dims = 2)) ./ n
    κ = tr(Cht \ GP) / T
    V1 = S1 - Sinf
    S2 = Sinf + κ * V1
    grad || return (S2, Float64[], Sinf, κ)
    gV1 = g1 .- gSinf
    ht = vec(sum((Zt * GP) .* Zt; dims = 2))     # φᵀ G̃⁻¹ G_𝒫 G̃⁻¹ φ
    h = vec(sum((Z * GP) .* Z; dims = 2))        # φᵀ G⁻¹ G_𝒫 G⁻¹ φ
    den = 1 .+ q .* ℓ
    Ac = 1 ./ den .+ w .* n .* ℓ ./ den .^ 2     # ∂c/∂w at fixed ℓ̃
    Bc = -w .* q ./ den .^ 2                     # ∂c/∂ℓ̃
    Kv(v) = vec(sum((Zt * (X' * (X .* v))) .* Zt; dims = 2)) ./ n   # K_ts = (φ_tᵀ G̃⁻¹ φ_s)² / n
    μ, ok = copy(ht), false                      # adjoint: μ + K (Bc ∘ μ) = h̃
    for _ in 1:3000
        μn = ht .- Kv(Bc .* μ)
        if maximum(abs, μn .- μ) <= 1e-12 * maximum(abs, μn)
            μ, ok = μn, true
            break
        end
        μ = μn
    end
    ok || (μ = (I + ((Zt * X') .^ 2 ./ n) .* Bc') \ ht)   # dense fallback
    gκ = (-Ac .* μ .+ κ .* h) ./ T
    return (S2, gSinf .+ κ .* gV1 .+ V1 .* gκ, Sinf, κ)
end

"""
    scr2_cost(c, prob, pool, weights, n; ridge = 1e-10, gradient = true)
        -> (; cost, gradient, relaxed, κ)

The SCR2 relaxation of the cost `c` for choosing `n` of the `pool` inputs, at `weights` on the pool
(nonnegative, summing to 1, each at most `1/n`). `c` is `Risk()` or `WithNoise(Risk(), σ²/n)`.

The weights are read as Poisson inclusion probabilities `π = n w`, and the relaxed cost
`S_∞ = cost(c.base, prob, pool, weights)` gets a self-consistent finite-`n` correction: the sampling
variance of the fit (and the label noise), inflated by `κ ≥ 1`, from the deterministic equivalent
`G̃ = Σ_t c_t φ_t φ_tᵀ`, `c_t = w_t / (1 + (1 − π_t) φ_tᵀ G̃⁻¹ φ_t / n)`, of `E[Ĝ⁻¹]`. At a vertex
(`1/n` on `n` inputs) `κ = 1` and the correction is the noise term alone, so SCR2 equals the exact
finite-`n` cost there; it diverges where sampling `n` inputs would give a near-singular fit.

Returns the SCR2 `cost` (`Inf` where the fixed point does not exist), its `gradient` in the
weights (through the fixed point, by an adjoint solve; empty when `gradient = false`), the relaxed
cost `relaxed` (`S_∞`, with no noise term) and `κ`. `ridge` regularizes `G_w` by `ridge · tr(G_w)/p`.
"""
function scr2_cost(c::DesignCost, prob::DesignProblem, pool, weights, n::Integer;
                   ridge = 1e-10, gradient = true)
    length(weights) == length(pool) ||
        throw(ArgumentError("got $(length(pool)) pool inputs and $(length(weights)) weights"))
    S, g, Sinf, κ = scr2_eval(scr2_setup(c, prob, pool, n), collect(float.(weights)); grad = gradient, ridge)
    return (; cost = S, gradient = g, relaxed = Sinf, κ)
end

# Capped Fisher–Rao (mirror) flow on f(w) = (S, ∇S, ...) from w; backtracking on the true S.
function scr_flow(f, w, n; maxiter = 300, η = 1.0, rtol = 1e-7)
    r = f(w)
    isfinite(r[1]) || throw(ArgumentError("infeasible start for the SCR flow"))
    h, it = NaN, 0
    for outer it in 1:maxiter
        g = r[2]
        λ = sum(w .* g)
        isnan(h) && (h = η / maximum(abs, g .- λ))
        accepted = false
        for _ in 1:30
            wt = project_capped(w .* exp.(-h .* (g .- λ)), 1 / n)
            rt = f(wt)
            if rt[1] < r[1]
                rel = (r[1] - rt[1]) / r[1]
                w, r, h, accepted = wt, rt, 1.5h, true
                rel < rtol && return (w, r, it)
                break
            end
            h /= 2
        end
        accepted || break
    end
    return (w, r, it)
end

"""
    scr2_weights(c, prob, pool, n; maxiter = 300, η = 1.0, rtol = 1e-7, ridge = 1e-10)
        -> (; weights, cost, relaxed, κ, iterations, start)

Steps 1–2 with the SCR2 relaxation (`scr2_cost`) in place of `S_∞`: the capped Fisher–Rao flow on
the SCR2 cost over the `pool`, with each weight at most `1/n`, stopping when a step lowers the cost
by less than `rtol` (relative). Use it to choose `n` inputs from a discrete pool near or above
`n = p` at low noise, where the relaxation `S_∞` is flat (`optimal_design(...; relaxation = :scr2)`).

The flow starts from uniform weights when SCR2 is finite there (`start = "uniform"`), else from the
optimum of the first-order correction (`"scr1"`), else from the largest blend of that optimum with
the better of its two roundings (top `n`, pivoted QR) that is finite (`"blend"`).
"""
function scr2_weights(c::DesignCost, prob::DesignProblem, pool, n::Integer; maxiter = 300, η = 1.0,
                      rtol = 1e-7, ridge = 1e-10)
    N = length(pool)
    1 <= n <= N || throw(ArgumentError("cannot choose n = $n of $N candidates"))
    s = scr2_setup(c, prob, pool, n)
    f2 = w -> scr2_eval(s, w; ridge)
    finite(w) = isfinite(scr2_eval(s, w; grad = false, ridge)[1])
    u = project_capped(fill(1 / N, N), 1 / n)
    if finite(u)
        w0, start = u, "uniform"
    else
        w1 = scr_flow(w -> scr1_eval(s, w; ridge), u, n; maxiter, η, rtol)[1]
        if finite(w1)
            w0, start = w1, "scr1"
        else
            vs = map((select_points(w1, n), qr_round(s.X, w1, n))) do sel
                v = zeros(N)
                v[sel] .= 1 / n
                v
            end
            v = argmin(v -> scr2_eval(s, v; grad = false, ridge)[1], vs)
            lo, hi = 0.0, 1.0
            for _ in 1:20
                m = (lo + hi) / 2
                finite((1 - m) .* v .+ m .* w1) ? (lo = m) : (hi = m)
            end
            w0, start = (1 - lo) .* v .+ lo .* w1, "blend"
        end
    end
    w, r, iterations = scr_flow(f2, w0, n; maxiter, η, rtol)
    return (; weights = w, cost = r[1], relaxed = r[3], κ = r[4], iterations, start)
end

# Spike-safe rounding of pool weights: the first min(n, p) inputs by column-pivoted QR of
# (diag(√w) X)ᵀ (largest weighted residual norm first, so M_TM is well conditioned at n ≈ p), the
# rest by largest weight.
function qr_round(X, w, n)
    p = size(X, 2)
    F = qr(Matrix((X .* sqrt.(w))'), ColumnNorm())
    first = F.p[1:min(n, p)]
    rest = [j for j in sortperm(w; rev = true) if !(j in first)]
    return sort([first; rest[1:n-length(first)]])
end
