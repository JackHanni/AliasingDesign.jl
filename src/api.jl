# One-call entry points: the four steps of the method, and the expected risk of any design.

# The design cost S for a budget of n points: `Risk()` or `Aliasing()`, plus the noise term with
# τ = σ²/n when there is label noise (the convention of the experiments).
function design_cost(cost::Symbol, noise::Real, n::Integer)
    base = cost === :risk ? Risk() : cost === :aliasing ? Aliasing() :
           throw(ArgumentError("cost must be :risk or :aliasing, got $(repr(cost))"))
    noise >= 0 || throw(ArgumentError("noise (σ) must be nonnegative, got $noise"))
    return noise == 0 ? base : WithNoise(base, noise^2 / n)
end

"""
    optimal_design(prob, n; noise = 0.0, candidates = prob.predict, discrete = false,
                   domain = extrema(candidates), cost = :risk, nstarts = discrete ? 2 : 1, seed = 1,
                   perturb_restarts = 0, relaxation = :auto, weights_kwargs = (;),
                   refine_kwargs = (;))
        -> (; points, cost, start, start_cost, weights, labels, start_costs, costs, winner, kicks)

Choose `n` training inputs for `prob` by the four steps of the method, in one call:

1–2. Fisher–Rao flow on weights over `candidates`, from uniform weights, with each weight capped
     at `1/n` (`optimize_weights`).
3.   Round to `n` inputs. Continuous (`discrete = false`): quantiles of the weights
     (`sample_points`) and the `n` largest weights (`select_points`), keeping the one with the
     lower exact cost. Discrete (`discrete = true`): the `n` largest weights.
4.   Refine on the exact finite-`n` cost: the particle flow inside `domain` (`optimize_points`)
     for continuous inputs; exchange of candidates (`exchange(...; fast = true)`) for a pool.

Arguments:
- `noise`: the standard deviation σ of the label noise; the cost is `S` plus `σ²/n` times the
  noise term (`WithNoise`). `noise = 0` gives the noiseless cost.
- `candidates`: the inputs the design may use, by default the prediction inputs of `prob`. For a
  continuous input, a sorted grid (steps 1–3 run on it, step 4 then moves the points freely
  within `domain`). For a pool (`discrete = true`), any vector of inputs, e.g. structure indices.
- `cost`: `:risk` (expected prediction risk, needs `predict` in `prob`) or `:aliasing`.
- `relaxation`: `:auto` (default: `:scr2` for a pool with `cost = :risk`, else `:fisher_rao`),
  `:fisher_rao` (steps 1–2 as above) or `:scr2` (pools only, `cost = :risk`): the
  flow runs on the SCR2 relaxation (`scr2_weights`), a self-consistent finite-`n` correction of
  `S_∞` that is exact at vertices, and step 3 makes two starts from its weights, `scr2` (the `n`
  largest) and `scr2-qr` (pivoted-QR rounding, well conditioned at `n ≈ p`), so `nstarts + 1`
  starts are run. For pools near or above `n = p` at low noise, where `S_∞` is flat in the weights
  (at `noise = 0` uniform weights tie). At `n = p` the roundings can be near singular: use
  `nstarts ≥ 2` (adds `natural`).
- `weights_kwargs`, `refine_kwargs`: keyword arguments passed to `optimize_weights` (or
  `scr2_weights`) and to
  `optimize_points` or `exchange` (e.g. `maxiter`).
- `nstarts`: multi-start. Steps 3–4 are run from `nstarts` starts and the design with the lowest
  exact cost is kept (label-free). Default: 2 for a pool (the relaxation's start(s) plus
  `natural`), 1 for continuous inputs. `nstarts = 1` is the single relaxation start above. Starts in
  order: continuous: `relaxation` (as above), the other rounding (`top-n` or `quantile`), `equal`
  (cell midpoints of `domain`), `equal-ends`, then random `jittered` equal spacing (±¼ cell),
  `stratified` (one uniform point per cell), `uniform`, cycling; discrete: `relaxation`,
  `natural` (the first `n` candidates), `greedy` (`greedy_select`, Frobenius costs), `quantile`
  (weight-CDF quantiles over the pool order), then `perturbed` (top `n` of log-normally perturbed
  weights) and `random` subsets, alternating. The relaxation can be a poor seed: when the
  continuum optimum is uniform but the finite-`n` one is not, or at `n ≈ p` in a pool, where
  exchange from different starts ends in different local optima.
- `seed`: seed of the random starts and kicks.
- `perturb_restarts`: kick the winner this many times (continuous: jitter of 0.1 mean spacing;
  discrete: ⌈n/10⌉ random swaps), refine again, and keep any improvement.

Returns the chosen inputs `points` (elements of `candidates` for a pool) and their exact `cost`,
the step-3 inputs `start` and their cost `start_cost`, and the step-2 `weights`; with the
multi-start, the start names `labels`, their costs before (`start_costs`) and after (`costs`)
step 4, the index `winner` of the start kept, and the number of accepted `kicks`.

# Example
```julia
prob = DesignProblem(legendre_basis(12); nmodeled = 6, prior = k -> 1 / k^2,
                     predict = range(-1, 1; length = 401))
d = optimal_design(prob, 8; noise = 0.01)
d.points, d.cost, expected_risk(prob, range(-1, 1; length = 8); noise = 0.01)
```
"""
function optimal_design(prob::DesignProblem, n::Integer; noise::Real = 0.0,
                        candidates = prob.predict, discrete::Bool = false,
                        domain = discrete ? nothing : extrema(candidates), cost::Symbol = :risk,
                        nstarts::Integer = discrete ? 2 : 1, seed = 1, perturb_restarts::Integer = 0,
                        relaxation::Symbol = :auto, weights_kwargs = (;), refine_kwargs = (;))
    candidates === nothing &&
        throw(ArgumentError("no candidates: pass `candidates`, or give the problem `predict` inputs"))
    nstarts >= 1 || throw(ArgumentError("nstarts must be at least 1, got $nstarts"))
    pool = collect(candidates)
    N = length(pool)
    1 <= n <= N || throw(ArgumentError("cannot choose n = $n of $N candidates"))
    c = design_cost(cost, noise, n)
    rng = Random.Xoshiro(seed)
    relaxation in (:auto, :fisher_rao, :scr2) ||
        throw(ArgumentError("relaxation must be :auto, :fisher_rao or :scr2, got $(repr(relaxation))"))
    relaxation === :auto && (relaxation = discrete && cost === :risk ? :scr2 : :fisher_rao)
    if relaxation === :scr2
        discrete || throw(ArgumentError("relaxation = :scr2 needs a pool (discrete = true)"))
        w = scr2_weights(c, prob, pool, n; weights_kwargs...).weights
        X = design_matrices(prob, pool)[1]
        relax = Pair{String,Vector{Int}}["scr2" => select_points(w, n), "scr2-qr" => qr_round(X, w, n)]
    else
        w = optimize_weights(c, prob, pool, fill(1 / N, N); cap = 1 / n, weights_kwargs...).weights
        relax = discrete ? Pair{String,Vector{Int}}["relaxation" => select_points(w, n)] : nothing
    end
    if discrete
        starts = discrete_starts(c, prob, pool, w, n, nstarts, rng, relax)
        refine = s -> (r = exchange(c, prob, pool, s; fast = true, refine_kwargs...); (r.selected, r.cost))
        start_costs = [AliasingDesign.cost(c, prob, pool[s]) for (_, s) in starts]
        kick = s -> kick_subset(s, N, rng)
    else
        issorted(pool) || throw(ArgumentError("continuous candidates must be a sorted grid"))
        starts = continuous_starts(c, prob, pool, w, n, nstarts, domain, rng)
        refine = x -> (r = optimize_points(c, prob, x; domain, refine_kwargs...); (r.points, r.cost))
        start_costs = [AliasingDesign.cost(c, prob, x) for (_, x) in starts]
        kick = x -> kick_points(x, domain, rng)
    end
    results = [refine(s) for (_, s) in starts]
    costs = last.(results)
    winner = argmin(costs)
    best, best_cost = results[winner]
    kicks = 0
    for _ in 1:perturb_restarts
        x, S = refine(kick(best))
        S < best_cost && ((best, best_cost) = (x, S); kicks += 1)
    end
    start = starts[winner][2]
    return (; points = discrete ? pool[best] : best, cost = best_cost,
            start = discrete ? pool[start] : start, start_cost = start_costs[winner], weights = w,
            labels = first.(starts), start_costs, costs, winner, kicks)
end

# Step-3 starts for `optimal_design`: name => inputs (continuous) or pool indices (discrete).
function continuous_starts(c, prob, pool, w, n, nstarts, domain, rng)
    lo, hi = domain === nothing ? extrema(pool) : domain
    relax = [sample_points(pool, w, n; domain = (lo, hi)), pool[select_points(w, n)]]
    k = argmin([cost(c, prob, t) for t in relax])
    h = (hi - lo) / n
    mid = lo .+ h .* ((1:n) .- 1/2)
    starts = Pair{String,Vector{Float64}}["relaxation" => relax[k], (k == 1 ? "top-n" : "quantile") => relax[3-k],
                                          "equal" => collect(mid), "equal-ends" => collect(range(lo, hi; length = n))]
    kinds = ("jittered", "stratified", "uniform")
    while length(starts) < nstarts
        kind = kinds[mod1(length(starts) - 3, 3)]
        x = kind == "jittered" ? mid .+ h .* (rand(rng, n) .- 1/2) ./ 2 :
            kind == "stratified" ? mid .+ h .* (rand(rng, n) .- 1/2) : lo .+ (hi - lo) .* rand(rng, n)
        push!(starts, kind => sort(clamp.(x, lo, hi)))
    end
    return starts[1:nstarts]
end

# `relax`: the relaxation's start(s); with k of them, nstarts + k − 1 starts in all.
function discrete_starts(c, prob, pool, w, n, nstarts, rng, relax)
    N = length(pool)
    k = length(relax) - 1
    m = nstarts + k
    starts = [relax; "natural" => collect(1:n)]
    m >= 3 + k && fast_supported(c) && push!(starts, "greedy" => greedy_select(c, prob, pool, n).selected)
    m > length(starts) && push!(starts, "quantile" => quantile_round(w, n))
    while length(starts) < m
        perturbed = isodd(length(starts) - k)
        s = perturbed ? select_points(w .* exp.(randn(rng, N) ./ 2), n) : sort(Random.randperm(rng, N)[1:n])
        push!(starts, (perturbed ? "perturbed" : "random") => s)
    end
    return starts[1:m]
end

# The n quantiles (i − ½)/n of the weight CDF over the pool order; a repeated index moves to the next free one.
function quantile_round(w, n)
    N = length(w)
    cdf = cumsum(w) ./ sum(w)
    used = falses(N)
    for i in 1:n
        j = clamp(searchsortedfirst(cdf, (i - 1/2) / n), 1, N)
        while used[j]
            j = mod1(j + 1, N)
        end
        used[j] = true
    end
    return findall(used)
end

function kick_subset(s, N, rng)
    out = copy(s)
    free = setdiff(1:N, s)
    k = min(cld(length(s), 10), length(free))
    out[Random.randperm(rng, length(out))[1:k]] = free[Random.randperm(rng, length(free))[1:k]]
    return sort(out)
end

function kick_points(x, domain, rng)
    lo, hi = domain === nothing ? extrema(x) : domain
    h = max(maximum(x) - minimum(x), eps()) / length(x)
    return sort(clamp.(x .+ h / 10 .* randn(rng, length(x)), lo, hi))
end

"""
    expected_risk(prob, points; noise = 0.0, cost = :risk)

The design cost `S` of the training inputs `points` (any design, e.g. a baseline), with the same
cost as `optimal_design`: the expected prediction risk (or `cost = :aliasing`), plus the noise
term for label noise of standard deviation `noise`.
"""
expected_risk(prob::DesignProblem, points; noise::Real = 0.0, cost::Symbol = :risk) =
    AliasingDesign.cost(design_cost(cost, noise, length(points)), prob, collect(points))
