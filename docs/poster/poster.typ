// Poster: AliasingDesign.jl — 48 × 36 in landscape, three columns.
//
// Layout and colours follow the course's PowerPoint template ("Standard 3 columns", 36x48 V2b):
// blue header with the BYU medallion and the course box, three rounded cards on a blue-grey
// gradient, centred underlined section headings, Times body text. Positions are the template's,
// in inches from the top-left corner.
//
// Open in the Typst app with the figures/ folder alongside. Placeholders (dashed boxes) and red
// TODO notes mark what still needs a figure or a number; search for "TODO" and "placeholder(".
// The cluster-expansion figures come from experiments/output/ce_budget/ after the budget run.
// No packages are used. Fonts: Carlito stands in for the template's Calibri, Times New Roman for
// Big Caslon in the course box.

// ---------------------------------------------------------------- template colours and fonts
#let navy   = rgb("#2C3F71")   // headings, body text, header stripe
#let header = rgb("#435FAA")   // header band
#let accent = rgb("#435FAA")   // placeholders
#let warn   = rgb("#B3261E")
#let pink   = rgb("#D2136E")   // course box text (theme accent2, 10% darker)

#let head-font = ("Carlito", "Lato")   // Carlito: metric clone of the template's Calibri
#let body-font = ("Times New Roman", "TeX Gyre Termes")
#let box-font  = ("Times New Roman", "TeX Gyre Termes")   // template: Big Caslon

#set page(width: 48in, height: 36in, margin: 0pt,
  // Slide background: navy at the bottom, through grey (34%), to pale blue at the top.
  fill: gradient.linear((rgb("#E3E8F4"), 0%), (rgb("#B4BCCA"), 66%), (navy, 100%), dir: ttb))
#set text(font: body-font, size: 38pt, fill: navy)
#set par(leading: 0.5em, spacing: 0.85em)
#set list(spacing: 0.65em, indent: 0.3em)
#set enum(spacing: 0.5em)
#set table(stroke: 1pt + navy.transparentize(55%), inset: 14pt)
#show math.equation: set text(font: ("TeX Gyre Termes Math", "New Computer Modern Math"))
#show figure.caption: set text(size: 30pt)

// Shrink text until it fits `width` (for the one-line title and subtitle).
#let fit(width, size, body) = context {
  let w = measure(text(size: size, body)).width
  text(size: if w > width { size * (width / w) } else { size }, body)
}

// A section: centred, bold, underlined heading in the heading font, then the body.
#let section(title, body) = block(width: 100%, breakable: false, {
  align(center, text(font: head-font, size: 46pt, weight: "bold", underline(offset: 7pt, title)))
  v(0.15in)
  body
})

// A dashed box where a figure will go.
#let placeholder(height, what) = rect(
  width: 100%, height: height, fill: white.transparentize(40%), radius: 10pt,
  stroke: (paint: accent, thickness: 2pt, dash: "dashed"),
  align(center + horizon, text(fill: accent, size: 24pt, what)),
)

#let todo(body) = text(fill: warn, weight: "bold")[TODO: #body]

// One step of the method, for the 2 × 2 grid.
#let step(num, title, body) = block(
  width: 100%, fill: white.transparentize(30%), radius: 10pt,
  stroke: 1.5pt + navy.transparentize(55%), inset: (x: 18pt, y: 14pt), breakable: false,
  [#text(font: head-font, weight: "bold", size: 36pt)[#num #h(0.3em) #title] \ #body],
)

// Steps 1–2 versus step 4, drawn with plain shapes: two mini-panels on a t axis.
#let green = rgb("#228B22")
#let red = rgb("#B22222")
#let harrow(x1, x2, y, color) = {
  let s = if x2 > x1 { 1 } else { -1 }
  place(top + left, line(start: (x1, y), end: (x2 - s * 0.16in, y), stroke: 3.5pt + color))
  place(top + left, polygon(fill: color, (x2, y), (x2 - s * 0.2in, y - 0.1in), (x2 - s * 0.2in, y + 0.1in)))
}
#let axis-y = 1.95in
#let panel-w = 4.35in
#let mini-panel(title, caption, body) = box(width: panel-w, height: 2.6in, {
  place(top + center, text(font: head-font, size: 28pt, weight: "bold", title))
  place(top + left, line(start: (0.1in, axis-y), end: (panel-w - 0.1in, axis-y), stroke: 2.5pt + navy))
  place(top + left, dx: panel-w - 0.28in, dy: axis-y + 0.04in, text(size: 26pt, style: "italic")[$t$])
  body
  place(bottom + center, text(font: head-font, size: 26pt, caption))
})
// Steps 1–2: fixed candidates, the weights (bar heights) change.
#let weight-panel = mini-panel([Steps 1–2], [weights change], {
  let old = 0.7in
  let new = (0.15, 1.4, 0.35, 0.1, 1.45, 0.25, 0.1, 1.2)
  for (i, h) in new.enumerate() {
    let x = 0.3in + i * 0.47in
    place(top + left, dx: x, dy: axis-y - old, rect(width: 0.28in, height: old,
      stroke: (paint: green.transparentize(35%), thickness: 2pt, dash: "dashed")))
    place(top + left, dx: x, dy: axis-y - h * 0.95in, rect(width: 0.28in, height: h * 0.95in,
      fill: green.transparentize(15%)))
  }
})
// Step 4, continuous: n points slide anywhere along t.
#let slide-panel = mini-panel([Step 4: continuous], [points slide], {
  let old = (0.9in, 2.0in, 3.2in)
  let new = (0.4in, 1.6in, 3.85in)
  for (a, b) in old.zip(new) {
    place(top + left, dx: a - 0.17in, dy: axis-y - 0.17in,
      circle(radius: 0.17in, stroke: (paint: red.transparentize(40%), thickness: 2.5pt, dash: "dashed")))
    harrow(a, b, axis-y - 0.6in, red)
    place(top + left, dx: b - 0.17in, dy: axis-y - 0.17in, circle(radius: 0.17in, fill: red))
  }
})
// Step 4, discrete: points sit on fixed candidates; one chosen candidate is swapped for an unused one.
#let swap-panel = mini-panel([Step 4: discrete], [rows swap], {
  let xs = range(8).map(i => 0.4in + i * 0.47in)
  let chosen = (0, 3, 5)
  for (i, x) in xs.enumerate() {
    place(top + left, dx: x - 0.11in, dy: axis-y - 0.11in, circle(radius: 0.11in, fill: luma(150)))
  }
  // 0 and 5 stay; 3 is swapped out for 7
  for i in (0, 5, 7) {
    place(top + left, dx: xs.at(i) - 0.17in, dy: axis-y - 0.17in, circle(radius: 0.17in, fill: red))
  }
  place(top + left, dx: xs.at(3) - 0.17in, dy: axis-y - 0.17in,
    circle(radius: 0.17in, stroke: (paint: red.transparentize(40%), thickness: 2.5pt, dash: "dashed")))
  harrow(xs.at(3), xs.at(7), axis-y - 0.6in, red)
})

// A column card: rounded, 2 pt navy border at 58% opacity, pale gradient (lighter at the top).
#let card(body) = block(
  width: 14.85in, height: 29.24in, radius: 0.49in, clip: true,
  fill: gradient.linear(rgb("#F3F5FA"), rgb("#CDD2DE"), dir: ttb),
  stroke: 2pt + navy.transparentize(42%),
  inset: (x: 0.45in, top: 0.3in, bottom: 0.3in),
  stack(spacing: 0.55in, ..body),
)

// ---------------------------------------------------------------- header
#place(top + left, rect(width: 48in, height: 5.25in, fill: header, stroke: 1pt + black))
#place(top + left, dy: 5.255in, rect(width: 48in, height: 0.167in, fill: navy))
#place(top + left, dx: 0.674in, dy: 0.16in, image("figures/byu_medallion.png", width: 4.83in))

#let title-box(dy, height, body) = place(top + left, dx: 6.49in, dy: dy,
  box(width: 34.99in, height: height, inset: 0.05in,
    align(center + horizon, text(font: head-font, fill: white, body))))
#title-box(0.51in, 1.79in, fit(34.8in, 104pt)[Generalized Aliasing Decomposition (GAD) Informs Experimental Design])
#title-box(2.30in, 1.40in, fit(34.8in, 80pt)[Optimal sampling to reduce projected risk in linear models])
#title-box(3.70in, 1.40in, text(size: 60pt)[Jack Hanni])

// Course box: pink gradient, thick blue-grey border, drop shadow.
#let course = box(width: 5.55in, inset: (x: 0.1in, top: 0.12in, bottom: 0.25in),
  fill: gradient.linear(rgb("#FFE0EA"), rgb("#FFC7D6"), rgb("#FFB3CB"), dir: ttb),
  stroke: 14pt + rgb("#5B6EA0"),
  align(center, text(font: box-font, fill: pink, {
    set par(leading: 0.3em, spacing: 0.3em)
    text(size: 52pt)[Theory of \ Predictive \ Modeling]
    v(0.1in)
    text(size: 36pt)[CS 580 / \ PHSCS 513R]
  })))
#context {
  let s = measure(course)
  place(top + left, dx: 41.97in + 0.12in, dy: 0.594in + 0.12in,
    rect(width: s.width + 14pt, height: s.height + 14pt, fill: black.transparentize(65%)))
}
#place(top + left, dx: 41.97in, dy: 0.594in, course)

// ---------------------------------------------------------------- columns
// Subscripts are upright letters: T training, P prediction, M modeled, U unmodeled.

#let col1 = (
  section[The question][
    Each training point is an expensive calculation or measurement. The model has *$p$ columns*;
    the budget is *$n$ rows*.
    #v(0.1in)
    #align(center)[#text(size: 46pt, weight: "bold")[Which $n$ rows should we compute?]]
    #v(0.1in)
    We choose them to minimize the prediction risk projected by the GAD.
  ],

  section[Background: aliasing (GAD)][
    Unmodeled features are explicit columns, not noise:
    $ mat(M_"TM", M_"TU"; M_"PM", M_"PU") vec(theta_"M", theta_"U") = vec(y_"T", y_"P") $
    Fitting the modeled block to the training rows,
    $ hat(theta)_"M" = M_"TM"^+ y_"T" = B theta_"M" + A theta_"U" $
    and the prediction error is
    $ y_"P" - hat(y)_"P" = mat(M_"PM", M_"PU") mat(I - B, -A; 0, I) vec(theta_"M", theta_"U") $
    #table(
      columns: (auto, 1fr), align: left,
      [$I - B$], [data insufficiency],
      [$A$], [*aliasing*: unmodeled signal in the fit],
      [$I$], [signal the model cannot represent],
    )
    All three depend on the design only, not on the labels.
  ],

  section[The cost][
    Prior $theta tilde.op N(0, Sigma)$ on the coefficients (how large each effect is expected to
    be, before measuring); noise $sigma^2$ on the labels (the measured outputs):
    $ S = 1/n_"P" norm(M_"P" E_theta Sigma^(1\/2))_F^2 + sigma^2/n_"P" norm(M_"PM" M_"TM"^+)_F^2 $
    - *First term:* error from $I - B$ and $A$, averaged over potential coefficients.
    - *Second term:* label noise passed through the fit (classical #box[I-optimality]).
  ],

  section[References][
    #grid(columns: (1fr, auto), column-gutter: 0.3in, align: (left + top, center + top),
      {
        set text(size: 26pt)
        enum(
          [M. K. Transtrum, G. L. W. Hart, T. J. Jarvis, J. P. Whitehead, _Aliasing and label-independent decomposition of risk_, arXiv:2408.08294.],
          [G. E. P. Box, N. R. Draper, _A basis for the selection of a response surface design_, JASA (1959).],
          [F. Pukelsheim, _Optimal Design of Experiments_, SIAM.],
          [S. Amari, _Information Geometry and Its Applications_, Springer.],
        )
      },
      // QR code to the repository (figures/qr_repo.svg, made with Python's qrcode).
      stack(spacing: 8pt,
        box(fill: white, radius: 8pt, inset: 6pt, image("figures/qr_repo.svg", height: 2.2in)),
        text(size: 20pt)[Code on GitHub]),
    )
  ],
)

#let col2 = (
  section[Method: four steps][
    Relax the $n$ rows to a sampling density $rho >= 0$ over the candidates and minimize
    $ L[rho] = S[rho] - lambda (integral rho(t) dif t - 1) $
    #v(0.1in)
    #grid(columns: (1fr, 1fr), gutter: 18pt,
      step[1][First variation][
        $ g(t) = (delta S)/(delta rho)(t) = lambda "on" op("supp") rho $
      ],
      step[2][Fisher–Rao flow][
        $ dot(w)_t = -w_t (g_t - sum_s w_s g_s) $
      ],
      step[3][Round to $n$ rows][
        Continuous: quantiles of $rho$ \ Discrete: $n$ largest weights
      ],
      step[4][Exact refinement][
        #box[Continuous: $t_i <- t_i - h thin partial_(t_i) S$]\ Discrete: swap rows
      ],
    )
    #v(0.1in)
    #grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.1in, weight-panel, slide-panel, swap-panel)
  ],

  section[The test systems][
    #grid(columns: (1fr, 1fr), gutter: 18pt,
      step[][Continuous: decaying exponentials][
        Choose $n$ times $t in [0, 10]$. Fit 8 rates; 25 more are unmodeled. \
        *Prior:* variance 1 (modeled), 0.01 (unmodeled). \
        *Noise:* $sigma = 10^(-3)$.
      ],
      step[][Discrete: cluster expansion][
        Choose $n$ of 2,346 crystal structures. Fit $p$ of 2,344 clusters. \
        *Prior:* variance $1 \/ ("size" times "diameter")^2$. \
        *Noise:* $sigma = 10^(-3)$.
      ],
    )
  ],

  section[Exponentials: when to measure?][
    #figure(image("figures/sloppy_p8.png", width: 92%),
      caption: [Left: $S$. Right: risk ÷ random; dashed: unmodeled variance 10× the assumed. (With truths from the prior, measured risk matches $S$.)])
    At $n = p = 8$: risk $9 times 10^10$ for random times (median; band 10–90%), 29 for steps 1–3,
    *$10^(-6)$ for steps 1–4*. Random times spike at $n = p$; steps 1–4 has no spike.
  ],
)

#let col3 = (
  section[Cluster expansion: which structures?][
    #figure(image("figures/ce_p100.png", width: 100%),
      caption: [Left: $S$. Right: risk ÷ random; dashed: every cluster variance 1.])
    - At $n = p$: risk 926 for random sets (median), 4.9 for greedy, 6.6 for steps 1–3,
      *2.4 for steps 1–4*.
    - Random sets need *1.4–2.4×* as many structures to match #box[steps 1–4] ($n = p$ to $1.5 p$);
      from $n = 2 p$, not even $4 p$ random structures do.
    - *Fewer clusters determined, lower risk.* At $n = p$, #box[steps 1–4] pins down 65 of 100
      clusters (greedy: 99) at half greedy's risk: leaving small-prior clusters unfit ($I - B$)
      is cheaper.
  ],

  section[Why step 4][
    Steps 1–2 pretend we can measure a fraction of every candidate. With little noise the best
    pretend design is a little of everything: on the cluster-expansion pool, an equal share of all
    2,346 structures. No $n$ real structures can match it, so rounding to the $n$ largest weights
    picks almost arbitrarily. Step 4 works with the $n$ real rows.
  ],

  section[Conclusions][
    - The choice of rows matters most when $n$ is close to $p$.
    - Rounding the relaxation loses most when $n$ is small; step 4 recovers it.
    - Cluster expansion at $n = p$: steps 1–4 has about 400× lower risk than random, 2× lower than greedy.
  ],

  section[Future work][
    - A crystal structure can't be nudged a little, so pretend it can: treat each row's cluster
      correlations as adjustable numbers, slide the $n$ rows downhill in $S$, then round each to
      the nearest real structure.
    - Heteroscedastic noise: input-dependent $sigma^2(t)$, with weighted least squares in the fit
      and in $S$.
  ],
)

#for (x, col) in ((1.01in, col1), (16.57in, col2), (32.14in, col3)) {
  place(top + left, dx: x, dy: 5.90in, card(col))
}
