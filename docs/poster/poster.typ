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

// The four fundamental subspaces of M_TM and where the GAD terms live (Strang-style picture).
#let orange = rgb("#C8641E")
#let arrow(p1, p2, color, w: 3.5pt) = {
  let (x1, y1) = p1
  let (x2, y2) = p2
  let dx = (x2 - x1) / 1in
  let dy = (y2 - y1) / 1in
  let len = calc.sqrt(dx * dx + dy * dy)
  let (ux, uy) = (dx / len, dy / len)
  let hl = 0.22
  let hw = 0.11
  let bx = x2 - ux * hl * 1in
  let by = y2 - uy * hl * 1in
  place(top + left, line(start: (x1, y1), end: (bx, by), stroke: w + color))
  place(top + left, polygon(fill: color, (x2, y2),
    (bx - uy * hw * 1in, by + ux * hw * 1in), (bx + uy * hw * 1in, by - ux * hw * 1in)))
}
// Oblique projection of 3D points (floats) to the page: x right, z up, depth y up and to the right.
#let p3(o, sc, v, kv: 1.0) = (o.at(0) + (v.at(0) + 0.5 * v.at(1)) * sc, o.at(1) - (v.at(2) + 0.45 * v.at(1)) * sc * kv)
#let vadd(..vs) = range(3).map(i => vs.pos().map(v => v.at(i)).sum())
#let vsc(v, k) = v.map(x => x * k)
#let seg(p1, p2, st) = place(top + left, line(start: p1, end: p2, stroke: st))
#let lbl(pt, dx, dy, body, fill: navy, size: 32pt) = place(top + left, dx: pt.at(0) + dx, dy: pt.at(1) + dy,
  text(font: body-font, size: size, fill: fill, body))
#let lblr(pt, dx, dy, w, body, fill: navy, size: 32pt) = place(top + left, dx: pt.at(0) + dx - w,
  dy: pt.at(1) + dy, box(width: w, align(right, text(font: body-font, size: size, fill: fill, body))))
// Colours by role: navy truth, green recovered, orange data insufficiency, red aliasing,
// grey model mismatch, purple estimate, slate the maps M_TM and M_TM⁺.
#let c-mis = luma(95)
#let c-map = luma(60)
// One 3D sketch: a plane through the origin (spanned by pa, pb) and the line through the origin
// perpendicular to it (unit normal nn). `front` draws the vectors on top.
#let space3d(o, sc, plane-col, line-col, front, pa: (1.0, 0.0, 0.15), pb: (0.0, 1.0, -0.1), kv: 1.0) = {
  // unit normal: pa × pb, normalized
  let cr = (pa.at(1) * pb.at(2) - pa.at(2) * pb.at(1), pa.at(2) * pb.at(0) - pa.at(0) * pb.at(2),
            pa.at(0) * pb.at(1) - pa.at(1) * pb.at(0))
  let nn = vsc(cr, 1 / calc.sqrt(cr.map(x => x * x).sum()))
  let P(v) = p3(o, sc, v, kv: kv)
  // faint axes
  for e in ((1.9, 0, 0), (0, 1.9, 0), (0, 0, 1.9)) {
    seg(P((0, 0, 0)), P(e), 1.2pt + luma(165))
  }
  // perpendicular line: the part behind (below) the plane first, dashed
  seg(P((0, 0, 0)), P(vsc(nn, -0.9)), (paint: line-col, thickness: 3pt, dash: "dashed"))
  // the plane
  let c = ((1.2, 1.1), (1.2, -1.1), (-1.2, -1.1), (-1.2, 1.1)).map(((i, j)) => P(vadd(vsc(pa, i), vsc(pb, j))))
  place(top + left, polygon(fill: plane-col.transparentize(72%), stroke: 2pt + plane-col, ..c))
  // the part of the line above the plane
  seg(P((0, 0, 0)), P(vsc(nn, 1.65)), 3pt + line-col)
  front(P, pa, pb, nn)
}
#let subspaces = box(width: 13.9in, height: 7.2in, {
  set text(font: head-font, size: 32pt)
  let sc = 1.78in
  let kv = 1.25
  let ol = (3.3in, 4.55in)
  let orr = (10.45in, 4.75in)
  place(top + left, dx: 0in, dy: 0in, text(weight: "bold", size: 32pt)[parameters $theta_"M" in RR^p$])
  place(top + right, dx: 0in, dy: 0in, text(weight: "bold", size: 32pt)[data $y_"T" in RR^n$])
  // ---- parameter space: row space (plane) and null space (perpendicular line)
  space3d(ol, sc, green, orange, kv: kv, (P, pa, pb, nn) => {
    let o3 = (0, 0, 0)
    let pin = vadd(vsc(pa, 1.1), vsc(pb, 0.6))           // B θ_M, in the row space
    let perp = vsc(nn, 1.1)                                // (I − B) θ_M, along the null space
    let th = vadd(pin, perp)                               // θ_M
    let al = vadd(vsc(pa, -0.3), vsc(pb, -1.0))            // A θ_U, aliasing, in the row space
    let est = vadd(pin, al)                                // θ̂_M = B θ_M + A θ_U
    // right-angle mark where (I − B)θ_M meets the plane
    let u = vsc(pin, -0.13 / calc.sqrt(pin.map(x => x * x).sum()))
    let w = vsc(nn, 0.13)
    place(top + left, polygon(stroke: 1.5pt + navy, fill: none,
      P(pin), P(vadd(pin, u)), P(vadd(pin, u, w)), P(vadd(pin, w))))
    arrow(P(o3), P(pin), green)
    arrow(P(pin), P(th), orange)                           // (I − B)θ_M, head to tail
    arrow(P(o3), P(th), navy)
    arrow(P(pin), P(est), red)                             // A θ_U, head to tail from B θ_M
    arrow(P(o3), P(est), purple)                           // θ̂_M
    lblr(P(th), -0.15in, -0.35in, 1.0in)[$theta_"M"$]
    lbl(P(pin), 0.22in, -0.15in, fill: green)[$B theta_"M"$]
    lbl(P(vsc(vadd(pin, th), 0.5)), 0.2in, -0.5in, fill: orange)[$(I - B) theta_"M"$]
    lbl(P(vsc(vadd(pin, est), 0.5)), 0.25in, 0.0in, fill: red)[$A theta_"U"$]
    lblr(P(est), -0.1in, 0.1in, 1.0in, fill: purple)[$hat(theta)_"M"$]
    lbl(P(vadd(vsc(pa, -1.2), vsc(pb, -1.1))), -0.2in, 0.1in, fill: green)[$op("row")(M_"TM")$]
    lblr(P(vsc(nn, 1.65)), -0.15in, 0.05in, 2.6in, fill: orange)[$op("null")(M_"TM")$]
  })
  // ---- data space: column space (plane) and left null space (perpendicular line)
  space3d(orr, sc, navy, c-mis, kv: kv, pa: (1.0, 0.0, 0.5), pb: (-0.2, 1.0, 0.05), (P, pa, pb, nn) => {
    let o3 = (0, 0, 0)
    let mt = vadd(vsc(pa, 0.9), vsc(pb, 0.9))              // M_TM θ_M, in the column space
    let inp = vadd(vsc(pa, -0.9), vsc(pb, 0.1))            // M_TM A θ_U: the part of M_TU θ_U the fit sees
    let res = vsc(nn, 0.9)                                 // not aliased, left null space
    let f = vadd(mt, inp)                                  // projection of y_T onto col(M_TM)
    let y = vadd(f, res)                                   // y_T = M_TM θ_M + M_TU θ_U
    // right-angle mark where the unaliased part meets the plane
    let u = vsc(inp, 0.13 / calc.sqrt(inp.map(x => x * x).sum()))
    let w = vsc(nn, 0.13)
    place(alignment.top + alignment.left, polygon(stroke: 1.5pt + c-mis, fill: none,
      P(f), P(vadd(f, vsc(u, -1))), P(vadd(f, vsc(u, -1), w)), P(vadd(f, w))))
    seg(P(mt), P(y), (paint: navy, thickness: 2.5pt, dash: "dashed"))   // M_TU θ_U (truth)
    arrow(P(o3), P(mt), navy)                              // M_TM θ_M (truth)
    arrow(P(o3), P(f), purple)                             // ŷ_T = M_TM θ̂_M (estimate)
    arrow(P(mt), P(f), red)                                // M_TM A θ_U (aliasing)
    arrow(P(f), P(y), c-mis)                               // model mismatch, head to tail
    arrow(P(o3), P(y), navy)                               // y_T (truth)
    lbl(P(mt), 0.2in, -0.25in)[$M_"TM" theta_"M"$]
    lbl(P(vsc(vadd(mt, y), 0.5)), 0.15in, -0.55in)[$M_"TU" theta_"U"$]
    lbl(P(vsc(vadd(mt, f), 0.5)), 0.0in, 0.15in, fill: red)[$M_"TM" A theta_"U"$]
    lbl(P(vsc(f, 0.55)), -0.05in, 0.3in, fill: purple)[$hat(y)_"T"$]
    place(alignment.top + alignment.left, dx: 9.4in, dy: 0.6in, box(width: 4.5in, align(alignment.right, text(font: body-font, size: 32pt, fill: c-mis)[model mismatch \ $M_"TU" theta_"U" - M_"TM" A theta_"U"$])))
    seg((10.9in, 1.6in), P(vsc(vadd(f, y), 0.55)), 1.2pt + c-mis)
    lblr(P(y), -0.12in, -0.5in, 1.0in)[$y_"T"$]
    lbl(P(vadd(vsc(pa, 1.2), vsc(pb, -1.1))), 0.15in, -0.1in, fill: navy)[$op("col")(M_"TM")$]
    lblr(P(vsc(nn, 1.65)), -0.15in, -0.2in, 2.8in, fill: c-mis)[$op("null")(M_"TM"^top)$]
  })
  // ---- maps between the spaces (bottom middle)
  arrow((5.0in, 5.85in), (7.4in, 5.85in), c-map)
  place(top + left, dx: 5.0in, dy: 5.2in, box(width: 2.4in, align(center, text(fill: c-map)[$M_"TM"$])))
  arrow((7.4in, 6.4in), (5.0in, 6.4in), c-map)
  place(top + left, dx: 5.0in, dy: 6.5in, box(width: 2.4in, align(center, text(fill: c-map)[$M_"TM"^+$])))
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
  section[Problem][
    Each training point is an expensive calculation or measurement. The model has *$p$ columns*;
    the budget is *$n$ rows*.
    #v(0.1in)
    #align(center)[#text(size: 46pt, weight: "bold")[Which $n$ rows should we compute?]]
  ],

  section[Background: aliasing (GAD)][
    #text(size: 48pt)[$ mat(M_"TM", M_"TU"; M_"PM", M_"PU") vec(theta_"M", theta_"U") = vec(y_"T", y_"P") $]
    Fit only the modeled block, with #box[$B = M_"TM"^+ M_"TM"$] and #box[$A = M_"TM"^+ M_"TU"$]:
    #text(size: 46pt)[$ hat(theta)_"M" = M_"TM"^+ y_"T" = B theta_"M" + A theta_"U" $]
    #table(
      columns: (auto, 1fr), align: left,
      [#text(fill: orange)[$I - B$]], [data insufficiency],
      [#text(fill: red)[$A$]], [*aliasing*: unmodeled signal in the fit],
      [$I$], [signal the model cannot represent],
    )
    All three depend on the design only, not on the labels.
    #v(0.15in)
    #subspaces
  ],

  section[The cost][
    Prior $theta tilde.op N(0, Sigma)$ on the coefficients; noise $sigma^2$ on the labels:
    #text(size: 42pt)[$ y_"P" - hat(y)_"P" = M_"P" E_theta theta, quad E_theta = mat(I - B, -A; 0, I) $]
    #text(size: 46pt)[$ S = 1/n_"P" norm(M_"P" E_theta Sigma^(1\/2))_F^2 + sigma^2/n_"P" norm(M_"PM" M_"TM"^+)_F^2 $]
    - *First term:* data insufficiency + aliasing, prior-averaged.
    - *Second term:* label noise through the fit (#box[I-optimality]).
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

  section[Results: exponentials, no spike at _n_ = _p_][
    #figure(image("figures/sloppy_p8.png", width: 100%),
      caption: [Left: $S$. Right: risk ÷ random; dashed: unmodeled variance 10× assumed.])
    At $n = p = 8$: random $10^10$, steps 1–3 29, *steps 1–4 $10^(-6)$*.
  ],
)

#let col3 = (
  align(center, text(size: 44pt, weight: "bold")[At $n = p$: 400× below random, 2× below greedy]),

  section[Results: cluster expansion][
    #figure(image("figures/ce_p100.png", width: 100%),
      caption: [Left: $S$. Right: risk ÷ random; dashed: every cluster variance 1.])
    - At $n = p$: random 926, greedy 4.9, steps 1–3 6.6, #box[*steps 1–4 2.4*].
    - Random needs *1.4–2.4×* as many structures (#box[$n = p$ to $1.5 p$]); beyond $2 p$, never
      within $4 p$.
    - *Fewer clusters determined, lower risk:* at $n = p$, #box[steps 1–4] fixes 65 of 100 clusters
      (greedy 99) at half greedy's risk.
  ],

  section[The relaxation can't see _n_; step 4 can][
    Steps 1–2 spread weight over every candidate, as if all were measured; no $n$ real rows can
    match that. Step 4 works on the $n$ real rows.
  ],

  section[Conclusions][
    - The choice of rows matters most when $n$ is close to $p$.
    - Rounding the relaxation loses most when $n$ is small; step 4 recovers it.
  ],

  section[Future work][
    - Discrete inputs: treat cluster correlations as continuous, slide the $n$ rows downhill in
      $S$, round to real structures.
    - Heteroscedastic noise $sigma^2(t)$ with weighted least squares.
  ],


  section[References and code][
    #align(center, text(size: 32pt, weight: "bold")[Code: github.com/JackHanni/AliasingDesign.jl])
    #v(0.1in)
    #grid(columns: (1fr, auto), column-gutter: 0.3in, align: (left + top, center + top),
      {
        set text(size: 26pt)
        enum(
          [M. K. Transtrum, G. L. W. Hart, T. J. Jarvis, J. P. Whitehead, _Generalized aliasing explains double descent and informs model design_, Phys. Rev. Research 7, 043268 (2025), doi:10.1103/qy5r-p5b7.],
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

#for (x, col) in ((1.01in, col1), (16.57in, col2), (32.14in, col3)) {
  place(top + left, dx: x, dy: 5.90in, card(col))
}
