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
                   domain = extrema(candidates), cost = :risk,
                   weights_kwargs = (;), refine_kwargs = (;))
        -> (; points, cost, start, start_cost, weights)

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
- `weights_kwargs`, `refine_kwargs`: keyword arguments passed to `optimize_weights` and to
  `optimize_points` or `exchange` (e.g. `maxiter`).

Returns the chosen inputs `points` (elements of `candidates` for a pool) and their exact `cost`,
the step-3 inputs `start` and their cost `start_cost`, and the step-2 `weights`.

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
                        weights_kwargs = (;), refine_kwargs = (;))
    candidates === nothing &&
        throw(ArgumentError("no candidates: pass `candidates`, or give the problem `predict` inputs"))
    pool = collect(candidates)
    N = length(pool)
    1 <= n <= N || throw(ArgumentError("cannot choose n = $n of $N candidates"))
    c = design_cost(cost, noise, n)
    w = optimize_weights(c, prob, pool, fill(1 / N, N); cap = 1 / n, weights_kwargs...).weights
    if discrete
        start_idx = select_points(w, n)
        start = pool[start_idx]
        start_cost = AliasingDesign.cost(c, prob, start)
        r = exchange(c, prob, pool, start_idx; fast = true, refine_kwargs...)
        points = pool[r.selected]
        return (; points, cost = r.cost, start, start_cost, weights = w)
    end
    issorted(pool) || throw(ArgumentError("continuous candidates must be a sorted grid"))
    tries = [sample_points(pool, w, n; domain), pool[select_points(w, n)]]
    costs = [AliasingDesign.cost(c, prob, t) for t in tries]
    k = argmin(costs)
    start, start_cost = tries[k], costs[k]
    r = optimize_points(c, prob, start; domain, refine_kwargs...)
    return (; points = r.points, cost = r.cost, start, start_cost, weights = w)
end

"""
    expected_risk(prob, points; noise = 0.0, cost = :risk)

The design cost `S` of the training inputs `points` (any design, e.g. a baseline), with the same
cost as `optimal_design`: the expected prediction risk (or `cost = :aliasing`), plus the noise
term for label noise of standard deviation `noise`.
"""
expected_risk(prob::DesignProblem, points; noise::Real = 0.0, cost::Symbol = :risk) =
    AliasingDesign.cost(design_cost(cost, noise, length(points)), prob, collect(points))
