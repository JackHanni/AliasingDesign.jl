# AliasingDesign.jl

Which $n$ experiments (or expensive calculations) should you run to fit a linear model with $p$
chosen columns? AliasingDesign picks the $n$ training inputs — the rows of the design matrix —
that minimize the expected prediction risk projected by the **Generalized Aliasing Decomposition
(GAD)**. The risk depends only on the design, not on the labels, so the design is chosen *before*
anything is measured.

A Theory of Predictive Modeling (CS 580) class project at BYU, by Jack Hanni.

## The idea

**The GAD.** Split the true model into modeled ($\mathcal M$, the $p$ columns of the fit) and
unmodeled ($\mathcal U$) features, evaluated at the training ($T$) and prediction ($P$) inputs:

```math
\begin{pmatrix} M_{TM} & M_{TU} \\ M_{PM} & M_{PU} \end{pmatrix}
\begin{pmatrix} \theta_M \\ \theta_U \end{pmatrix} = \begin{pmatrix} y_T \\ y_P \end{pmatrix}.
```

Least squares on the modeled block gives $\hat\theta_M = M_{TM}^+ y_T = B\theta_M + A\theta_U$ with
$B = M_{TM}^+ M_{TM}$ and $A = M_{TM}^+ M_{TU}$. The prediction error is
$y_P - \hat y_P = M_P E_\theta \theta$, with

```math
E_\theta = \begin{pmatrix} I - B & -A \\ 0 & I \end{pmatrix}
```


| Term | Meaning |
|---|---|
| $I - B$ | data insufficiency: modeled directions the rows cannot pin down |
| $A$ | aliasing: unmodeled signal leaking into the fit |
| $I$ | signal the model cannot represent |

**The cost.** With a prior $\theta \sim N(0, \Sigma)$ and label noise $\sigma^2$, the expected
prediction risk of a design is

```math
S = \frac{1}{n_P}\big\lVert M_P E_\theta \Sigma^{1/2}\big\rVert_F^2
  + \frac{\sigma^2}{n_P}\big\lVert M_{PM} M_{TM}^+\big\rVert_F^2 ,
```

the prior-averaged GAD error plus the classical I-optimality (prediction variance) term.

**The method: four steps.**

1. **First variation.** Relax the $n$ rows to a sampling density $\rho$ and minimize
   $S[\rho] - \lambda(\int \rho - 1)$; optimal when $g(t) = \delta S/\delta\rho(t) = \lambda$ on the support of $\rho$.
2. **Fisher–Rao flow.** Move weight from high $g$ to low $g$: $\dot w_t = -w_t (g_t - \sum_s w_s g_s)$
   (gradient flow in the Fisher–Rao metric; `optimize_weights`).
3. **Round to $n$ rows.** Quantiles of $\rho$ for a continuous input (`sample_points`); the
   $n$ largest weights on a discrete candidate pool (`select_points`).
4. **Exact refinement** of the finite - $n$ cost: a particle flow
   $t_i \leftarrow t_i - h \partial S/\partial t_i$ for continuous inputs (`optimize_points`), or
   exchange (swap rows) on a pool (`exchange`).

`optimal_design(prob, n)` runs all four steps in one call; `expected_risk(prob, points)` scores any
design with the same cost.

Step 4 matters most when $n$ is close to $p$: there the relaxation (which acts as if every
weighted candidate were measured) can be nearly blind to $n$. The derivations, with the reasoning
behind every choice, are in [`docs/project_plan.md`](docs/project_plan.md).

## Install

Julia ≥ 1.10.

```julia
using Pkg
Pkg.add(url = "https://github.com/JackHanni/AliasingDesign.jl")
# or, from a local clone:  Pkg.develop(path = "path/to/AliasingDesign.jl")
```

## Example

Fit 6 of 12 Legendre polynomials on $[-1, 1]$ from 8 measurements with label noise
$\sigma = 0.01$:

```julia
using AliasingDesign

prob = DesignProblem(legendre_basis(12); nmodeled = 6, prior = k -> 1 / k^2,
                     predict = range(-1, 1; length = 401))   # truth: 12 Legendre polynomials
d = optimal_design(prob, 8; noise = 0.01)                  # steps 1–4

println("equally spaced: ", expected_risk(prob, range(-1, 1; length = 8); noise = 0.01))
println("steps 1–3:      ", d.start_cost)
println("steps 1–4:      ", d.cost, "  at t = ", round.(d.points; digits = 3))
```

```
equally spaced: 0.01078993191657351
steps 1–3:      0.01215790265318013
steps 1–4:      0.005333268141346418  at t = [-0.962, -0.774, -0.519, -0.184, 0.184, 0.519, 0.774, 0.962]
```

For a discrete pool of candidates (e.g. crystal structures), pass them and set `discrete = true`:
`optimal_design(prob, n; candidates = pool, discrete = true)`. The individual steps
(`optimize_weights`, `sample_points` / `select_points`, `optimize_points` / `exchange`) and the
greedy baseline `greedy_select` are exported for finer control; every exported function has a
docstring (`?optimal_design` in the REPL).

### Multi-start

Step 4 is a local search, so it can stall where step 3 starts it. For example, when the relaxed
optimum is uniform (a Fourier basis), step 4 can stay at equal spacing. With `nstarts`, steps 3–4
run from several starts and the design with the lowest exact cost is kept (still label-free):

```julia
d = optimal_design(prob, 8; noise = 0.01, nstarts = 8)
d.cost, d.labels[d.winner]       # best cost, and which start produced it
```

Continuous starts: the relaxation's quantiles and top weights, equal spacing, and jittered,
stratified and uniform random points. Discrete starts: the relaxation's rounding, natural order,
greedy, quantile rounding and random subsets. `seed` fixes the random starts;
`perturb_restarts = k` adds `k` perturb-and-refine attempts on the winner. `nstarts = 1` (the
default for continuous inputs) is the single relaxation start; for a pool the default is
`nstarts = 2`, which adds the natural order. Per-start results are in `d.labels`, `d.start_costs` and
`d.costs`.

On the example above, `nstarts = 8` lowers the cost from 0.005333 to 0.005312. In tests with 8
starts the cost was never worse than one start: 0.45 of it on a Fourier problem (n = 7) and 0.56
on a synthetic cluster-expansion pool (n = 2p), at 1.2–70× the run time. Use `nstarts ≈ 8` when
n is near p (within about 2p) and for discrete pools.

For a discrete pool with `cost = :risk`, the default `relaxation = :auto` uses SCR2
(`scr2_weights`) in place of the relaxation of steps 1–2; pass `relaxation = :fisher_rao` for the
previous behaviour (continuous candidates and `cost = :aliasing` always use Fisher–Rao). On a
cluster-expansion pool (FCC binary, p = 100, 50 prior truths, paired) SCR2 lowered the held-out
risk at n = p by 12 % relative to the Fisher–Rao start (4.3 paired SE) and was the best start at
n = 2p. It reads the weights as inclusion probabilities
`π = n w` and adds a self-consistent finite-`n` sampling correction, so at zero noise uniform
weights no longer tie. At a vertex it equals the exact cost. Its weights give two starts, top-`n`
and pivoted-QR rounding, and exchange runs from each. At exactly `n = p` the roundings can be
near singular; the default `nstarts = 2` for pools adds the natural order, which covers that case. On random-feature pools (p = 15,
n = p to 2p, zero noise) it lowered the cost in 10 of 12 cases, by up to 8 %. On a 1D Legendre
grid pool it can be worse (7 % at n = 7, p = 5), so compare it with the default start
(`expected_risk`).

```julia
d = optimal_design(prob, n; candidates = pool, discrete = true)   # SCR2 + natural by default
```

## Repository layout

```
src/
  AliasingDesign.jl   module and exports
  problem.jl          DesignProblem: basis, modeled/unmodeled split, prior, prediction inputs
  operators.jl        design matrices and the GAD operators (B, A, I − B, E_θ)
  costs.jl            costs (Risk, Aliasing, WithNoise), first variation, Fisher–Rao flow (optimize_weights)
  scr2.jl             SCR2 relaxation for pools (scr2_cost, scr2_weights)
  gradients.jl        exact finite-n cost gradients with respect to the points
  design.jl           steps 3–4: sample_points, select_points, optimize_points, exchange
  selection.jl        fast pool selection: low-rank swap updates, greedy_select, fast exchange
  bases.jl            Legendre, monomial, Gaussian-bump, Fourier and equation-of-state bases
  api.jl              one-call entry points: optimal_design, expected_risk
test/                 unit tests (operators, costs, optimizers, bases, one-call API)
experiments/          experiment scripts (own environment, with Plots); see experiments/README.md
  ce_budget.jl        cluster expansion: which n of 2,346 structures to compute, budget sweep
  sloppy.jl           decaying exponentials: which n measurement times, n from 2 to 64
  cluster_expansion*.jl, aspect_ratio.jl, fourier.jl, equation_of_state.jl, benchmark_*.jl
  slurm/run.sh        Slurm batch script (BYU Research Computing)
docs/
  project_plan.md                    the plan: derivations, method, experiments, findings
  calculus_of_variations_primer.md   background for the first variation
  poster/                            the poster (Typst) and make_figures.jl for its figures
```

## Reproducing the poster

```
# decaying exponentials (a few minutes on a laptop)
EXTRA_VAR=0.01 julia -t auto --project=experiments experiments/sloppy.jl

# cluster expansion, p = 100 (about 50 min on 32 cores; on a Slurm cluster:)
sbatch --time 04:00:00 --cpus-per-task 32 --mem 32G \
       --export=ALL,P_LIST=100,EXCHANGE_SWEEPS=200 experiments/slurm/run.sh experiments/ce_budget.jl

# the two figures, into docs/poster/figures/
julia --project=experiments docs/poster/make_figures.jl
```

The cluster-expansion pool (JuCE's 2,346 FCC binary structures, `experiments/data/`) is private
and not in this repository. Without it, `experiments/ce_pool.jl` builds a small demo pool (every
distinct binary configuration on periodic rings of 1–10 sites), so the scripts run, but the
cluster-expansion numbers below need the JuCE pool.

## Results

![Cluster expansion, p = 100](docs/poster/figures/ce_p100.png)

**Cluster expansion, p = 100 clusters.** Left: design cost $S$ vs. the budget $n$. Right:
held-out risk ÷ the median random set, for synthetic truths from the prior (solid) and from a
wrong prior (dashed: every cluster variance 1). At $n = p$ the held-out risk is 926 for random
sets (median), 4.9 for greedy, 6.6 for steps 1–3 and **2.4 for steps 1–4**: about 400× lower
than random and 2× lower than greedy. Random sets need 1.4–2.4× as many structures to match.

![Decaying exponentials, p = 8](docs/poster/figures/sloppy_p8.png)

**Decaying exponentials, 8 modeled rates (0.1–10), 25 unmodeled.** Random and fixed grids of
measurement times spike at $n = p$ (risk about $10^{10}$ for random times, 29 for steps 1–3);
steps 1–4 has no spike (about $10^{-6}$), and stays best when the unmodeled variance is 10× the assumed.

## Tests

```
julia run_tests.jl            # readable report; add --verbose for full stack traces
```

or `Pkg.test()` from the package environment. CI runs the tests on every push to `main`.

## References

- M. K. Transtrum, G. L. W. Hart, T. J. Jarvis, J. P. Whitehead, *Generalized aliasing explains
  double descent and informs model design*, Phys. Rev. Research **7**, 043268 (2025),
  [doi:10.1103/qy5r-p5b7](https://doi.org/10.1103/qy5r-p5b7).
- G. E. P. Box, N. R. Draper, *A basis for the selection of a response surface design*, JASA (1959).
- F. Pukelsheim, *Optimal Design of Experiments*, SIAM.
- S. Amari, *Information Geometry and Its Applications*, Springer.

## License

See [LICENSE](LICENSE).
