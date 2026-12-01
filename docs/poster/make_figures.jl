# Poster figures, from the experiment outputs. One figure per experiment, two panels against n:
#   left:  the design cost S (the GAD's expected risk, from the design alone, with the held-out inputs
#          as prediction points), every design, random as median and 10–90% band;
#   right: each design's held-out risk divided by the median random set's at the same n, for truths
#          drawn from the prior S assumes (solid) and from a wrong prior (dashed): cluster expansion,
#          every cluster variance 1; exponentials, unmodeled variance 10× the assumed. Below 1 beats
#          random; solid and dashed together means the advantage survives a wrong prior. (With truths
#          from the prior, the held-out risk itself is a Monte Carlo estimate of S.)
# Writes into figures/:
#   ce_p<P>.png      cluster expansion (experiments/output/ce_budget/, the current ce_budget.jl);
#   sloppy_p8.png    decaying exponentials (experiments/output/sloppy/budget_extra_0.01.csv).
#
#   julia --project=experiments docs/poster/make_figures.jl     (from the repository root)
#
# Settings: P (100), the cluster-expansion p; FIG_DIR (figures/); ONLY ("ce", "sloppy" or both).
# Every plot shows the method (steps 1–4) and steps 1–3 alone; random, the natural ordering,
# greedy and the fixed time grids are comparisons.

using DelimitedFiles, Plots, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "experiments", "output")
const FIG = get(ENV, "FIG_DIR", joinpath(@__DIR__, "figures"))
const P = parse(Int, get(ENV, "P", "100"))
const ONLY = get(ENV, "ONLY", "ce,sloppy")

default(fontfamily = "Computer Modern", linewidth = 3, markersize = 6, markerstrokewidth = 0,
        guidefontsize = 22, tickfontsize = 18, legendfontsize = 17, titlefontsize = 22,
        grid = true, gridalpha = 0.25, framestyle = :box, dpi = 300)
const COL = Dict("random" => :steelblue, "natural" => :darkorange, "greedy" => :mediumpurple,
                 "steps 1–3" => :forestgreen, "steps 1–4" => :firebrick)

function readcsv(file)
    data, header = readdlm(file, ','; header = true)
    return Dict(String(h) => data[:, i] for (i, h) in enumerate(vec(header)))
end

quants(v) = (quantile(v, 0.1), median(v), quantile(v, 0.9))
pow10(es) = (10.0 .^ es, ["10^{$(replace(string(e), "-" => "−"))}" for e in es])   # y ticks as powers of ten (Unicode minus)
triples(vs) = Tuple([q[i] for q in quants.(vs)] for i in 1:3)

# Left: design cost S, with the random band. Right: held-out risk ÷ random median, solid for the
# prior truth and dashed for the wrong prior. `band` is (ns, S quantiles) for the random sets;
# `series` lists (label, color, ns, S, ratio_prior, ratio_wrong).
function two_panels(title, xlabel, band, series; p = nothing, xscale = :identity, xticks = :auto,
                    random_label = "random (median, 10–90%)")
    fig = plot(layout = (1, 2), size = (1600, 640), yscale = :log10, xscale = xscale,
               legend = :topright, left_margin = 10Plots.mm, bottom_margin = 8Plots.mm,
               right_margin = 8Plots.mm, top_margin = 2Plots.mm,
               plot_title = title, plot_titlefontsize = 24, plot_titlevspan = 0.1)
    ns, (lo, med, hi) = band
    plot!(fig[1], ns, med; ribbon = (med .- lo, hi .- med), fillalpha = 0.4, color = COL["random"],
          label = random_label, ylabel = "design cost S", title = "design cost S", xlabel, xticks)
    hline!(fig[2], [1.0]; color = COL["random"], linewidth = 2.5, label = "random")
    for (label, color, x, S, Rp, Rw) in series
        # Markers on short (sparse) series and always on the method's curves (steps 1–3, 1–4).
        method = label in ("steps 1–3", "steps 1–4")
        m = (length(x) < 20 || method) ? :circle : :none
        ms = length(x) < 20 ? 6 : 4
        plot!(fig[1], x, S; color, label, marker = m, markersize = ms)
        plot!(fig[2], x, Rp; color, label = "", marker = m, markersize = ms)
        plot!(fig[2], x, Rw; color, label = "", linestyle = :dot, linewidth = 4, marker = m, markersize = ms)
    end
    plot!(fig[2], [NaN], [NaN]; color = :black, label = "prior truth")              # line-style key
    plot!(fig[2], [NaN], [NaN]; color = :black, linestyle = :dot, linewidth = 4, label = "wrong prior")
    plot!(fig[2]; title = "held-out risk ÷ random", ylabel = "risk ÷ random median", xlabel, xticks,
          legend = :bottomright)
    if p !== nothing
        vline!(fig[1], [p]; color = :gray, linestyle = :dash, linewidth = 2, label = "n = p")
        vline!(fig[2], [p]; color = :gray, linestyle = :dash, linewidth = 2, label = "")
    end
    return fig
end

ratios(label, Rp, Rw, x) = println(label, " ratio prior / wrong: ",
    join(["n=$n $(round(a; sigdigits = 2))/$(round(b; sigdigits = 2))" for (n, a, b) in zip(x, Rp, Rw)], ", "))

# ---------------------------------------------------------------- cluster expansion
if occursin("ce", ONLY)
    dense = readcsv(joinpath(ROOT, "ce_budget", "budget_dense.csv"))
    sparse = readcsv(joinpath(ROOT, "ce_budget", "budget_sparse.csv"))
    any(dense["p"] .== P) || error("no p = $P rows in budget_dense.csv: run ce_budget.jl with P_LIST=$P first")
    pick(t, d, n, col) = Float64.(t[col][(t["p"] .== P) .& (t["n"] .== n) .& startswith.(String.(t["design"]), d)])
    S_, RP, RW = "expected_risk", "heldout_risk_truth_prior", "heldout_risk_truth_unit"
    ns = sort(unique(Int.(dense["n"][dense["p"] .== P])))
    nsp = sort(unique(Int.(sparse["n"][sparse["p"] .== P])))
    near(n) = ns[argmin(abs.(ns .- n))]                     # random median at the nearest dense n
    rmed(n, col) = median(pick(dense, "random", near(n), col))
    band = (ns, triples([pick(dense, "random", n, S_) for n in ns]))
    series = Any[]
    for (d, label, key, x, t) in [("natural", "natural ordering", "natural", ns, dense), ("greedy", "greedy", "greedy", ns, dense),
                                  ("Fisher–Rao + rounding", "steps 1–3", "steps 1–3", nsp, sparse),
                                  ("steps 1–4", "steps 1–4", "steps 1–4", nsp, sparse)]
        push!(series, (label, COL[key], x, [only(pick(t, d, n, S_)) for n in x],
                       [only(pick(t, d, n, RP)) / rmed(n, RP) for n in x],
                       [only(pick(t, d, n, RW)) / rmed(n, RW) for n in x]))
    end
    for e in series[2:4]; ratios(e[1], e[5], e[6], e[3]); end
    fig = two_panels("Cluster expansion, p = $P", "training structures n", band, series; p = P,
                     random_label = "random")
    plot!(fig[1]; yticks = pow10(0:4), ylims = (0.8, 1e7), xlims = (15, 410), xticks = 100:100:400)  # headroom for the legend
    plot!(fig[2]; yticks = pow10(-3:3), ylims = (5e-4, 2e4), xlims = (15, 410), xticks = 100:100:400)
    savefig(fig, joinpath(FIG, "ce_p$P.png"))
    println("wrote ce_p$P.png")
end

# ---------------------------------------------------------------- decaying exponentials
# 25 unmodeled rates, prior variance 0.01. Steps 1–3 is the better (lower design cost S) of the two
# roundings at each n, "n largest weights" and "quantile", which is also the start step 4 uses;
# "particle flow" is steps 1–4 for a continuum (the n times move freely in [0, 10]).
if occursin("sloppy", ONLY)
    s = readcsv(joinpath(ROOT, "sloppy", "budget_extra_0.01.csv"))
    sn, sdes = Int.(s["n"]), String.(s["design"])
    sp(d, n, col) = Float64.(s[col][(sn .== n) .& startswith.(sdes, d)])
    ns = sort(unique(sn))
    S_, RP, RW = "expected_risk", "heldout_risk", "heldout_risk_mismatch"
    rmed(n, col) = median(sp("random", n, col))
    band = (ns, triples([sp("random", n, S_) for n in ns]))
    one(d, n, col) = only(sp(d, n, col))
    better(n) = one("n largest", n, S_) <= one("quantile", n, S_) ? "n largest" : "quantile"
    entry(label, key, f) = (label, COL[key], ns, [one(f(n), n, S_) for n in ns],
                            [one(f(n), n, RP) / rmed(n, RP) for n in ns],
                            [one(f(n), n, RW) / rmed(n, RW) for n in ns])
    series = Any[entry("evenly spaced", "natural", n -> "even grid"), entry("log-spaced", "greedy", n -> "log grid"),
                 entry("steps 1–3", "steps 1–3", better), entry("steps 1–4", "steps 1–4", n -> "particle flow")]
    for e in series[2:4]; ratios(e[1], e[5], e[6], e[3]); end
    fig = two_panels("Decaying exponentials, p = 8", "measurement times n", band, series;
                     p = 8, random_label = "random", xscale = :log10, xticks = ([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"]))
    plot!(fig[1]; yticks = pow10(-6:6:18), ylims = (1e-8, 1e30), legend = :topright, xlims = (1.9, 68))   # headroom for the legend
    plot!(fig[2]; yticks = pow10(-15:5:0), ylims = (1e-18, 30), xlims = (1.9, 68))
    savefig(fig, joinpath(FIG, "sloppy_p8.png"))
    println("wrote sloppy_p8.png")
end
