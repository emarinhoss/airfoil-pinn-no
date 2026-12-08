# ruff: noqa: E501
"""The study guide: one HTML page for a reader who must answer questions on the talk. Every number in
an entry is a placeholder filled from the records. Equations are LaTeX, rendered by MathJax."""

import html

import figures

MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"

E = figures.EQUATIONS

# Each entry: part key, then title, definition, relations (LaTeX), variables (symbol, meaning, code
# name), the slide titles that use it, the record in words, and interview questions.
ENTRIES = [
    (
        "A",
        {
            "title": "The floor",
            "definition": "The floor is the error of SU2 itself on the 256x97 grid, scored against SU2 on "
            "the 512x193 grid. It sets the best error that a method trained on 256x97 data "
            "can expect. The study gives every error as a multiple of the floor.",
            "relations": [r"r = \dfrac{e_{\mathrm{method}}}{e_{\mathrm{floor}}}"],
            "variables": [
                ("e_method", "near-field error of a method on a test group", "near_field_rel_l2_mean"),
                ("e_floor", "near-field error of SU2 on the same group", "floor_mean"),
            ],
            "slides": ["The scorer and the floor", "Accuracy by method"],
            "record": "scores",
            "qa": [
                (
                    "Why show errors as multiples of the floor?",
                    "The floor is the error that comes from the grid alone. A multiple of {floor_r} "
                    "means the method is as good as SU2 on the same grid. The floor is {floor_nf_sub} in "
                    "range on subcritical cases.",
                )
            ],
        },
    ),
    (
        "A",
        {
            "title": "The near-field error",
            "definition": "The near-field error compares the flow state of a method with the truth at the "
            "nodes close to the airfoil. It subtracts the free stream from both states. Each "
            "node counts with the area of its cell.",
            "relations": [E["near_field"]],
            "variables": [
                ("a_i", "area of the cell at node i", "node_areas"),
                ("q_i", "state of the method at node i", "pred_q"),
                (r"q^{\mathrm{t}}_i", "true state at node i", "true_q"),
                (r"q_\infty", "free-stream state", "freestream_q"),
            ],
            "slides": ["The near-field measure", "The scorer and the floor"],
            "record": "scores",
            "qa": [
                (
                    "What does a value of one mean?",
                    "The error is as large as the flow disturbance itself. The FNO scores {fno_nf_sub} "
                    "on in-range subcritical cases.",
                )
            ],
        },
    ),
    (
        "A",
        {
            "title": "Break-even",
            "definition": "The break-even is the number of new cases at which a trained model costs less "
            "than solving each case with SU2. The model has a fixed cost and a small cost "
            "for each case.",
            "relations": [E["break_even"]],
            "variables": [
                (
                    "F",
                    "fixed cost: the training campaign, the model search and the final training",
                    "fixed",
                ),
                ("c_SU2", "CPU time of one SU2 case", "per_cpu"),
                ("c_model", "cost of one answer from the trained model", "per"),
            ],
            "slides": ["Cost and break-even", "Cost bases"],
            "record": "costs",
            "qa": [
                (
                    "When does the FNO repay its training?",
                    "After {be_fno} new cases. The fixed cost is {fno_fixed_hours}, and the training "
                    "campaign is most of it. POD breaks even after {be_pod} cases.",
                ),
                (
                    "Why does the PINN cost ratio change with the time basis?",
                    "The PINN trains on a GPU and then on a CPU. The ratio to SU2 is {pinn_ratio_wall} "
                    "on wall time and {pinn_ratio_cpu} on CPU time.",
                ),
            ],
        },
    ),
    (
        "B",
        {
            "title": "The Fourier neural operator",
            "definition": "An FNO learns a map from the inputs on a grid to the flow field on the same "
            "grid. Each layer transforms the field, multiplies a few low modes by learned "
            "weights, transforms back and adds a pointwise linear path.",
            "relations": [E["fourier_layer"]],
            "variables": [
                ("v_l", "field after layer l", "h"),
                ("W", "pointwise linear path", "pointwise"),
                ("R", "learned weights on the retained modes", "spectral"),
                (r"\mathcal{F}", "Fourier transform", "rfft2"),
            ],
            "slides": ["The question", "The Fourier layer"],
            "record": "scores",
            "qa": [
                (
                    "Why does the radial direction need padding?",
                    "The field is not periodic from the wall to the outer boundary. Without padding the "
                    "transform wraps the outer boundary onto the wall.",
                ),
                (
                    "How good is the FNO?",
                    "In range it scores {fno_r_sub} times the floor on subcritical cases and {fno_r_sup} "
                    "times on supercritical cases. In extrapolation it scores {fno_r_ext} times.",
                ),
            ],
        },
    ),
    (
        "B",
        {
            "title": "The POD baseline",
            "definition": "POD builds a linear basis from the training fields. A radial basis function "
            "interpolates the weight of each mode over the inputs. It is a strong linear "
            "baseline.",
            "relations": [r"u(\mu) \approx \sum_k a_k(\mu)\,\phi_k"],
            "variables": [
                (r"\phi_k", "POD mode k", "basis"),
                (r"a_k(\mu)", "weight of mode k at inputs mu", "predict"),
            ],
            "slides": ["The question", "Accuracy by method"],
            "record": "pod",
            "qa": [
                (
                    "Where does POD lose to the FNO?",
                    "On supercritical cases with shocks. POD scores {pod_r_sup} times the floor and the "
                    "FNO scores {fno_r_sup} times.",
                )
            ],
        },
    ),
    (
        "B",
        {
            "title": "The physics-informed network",
            "definition": "A PINN learns one case from the equations alone. The loss has the residual of "
            "the equations and the boundary conditions. It trains again for each case.",
            "relations": [
                r"\mathcal{L} = \mathcal{L}_{\mathrm{residual}} + \lambda\,\mathcal{L}_{\mathrm{boundary}}"
            ],
            "variables": [
                (
                    r"\mathcal{L}_{\mathrm{residual}}",
                    "residual of the equations at sample points",
                    "residual",
                ),
                (r"\lambda", "weight of the boundary term", "weights"),
            ],
            "slides": ["Where the PINN failed", "The stage five gate"],
            "record": "scores",
            "qa": [
                (
                    "Why did the PINN fail?",
                    "Lift is too low on {pinn_cases_lift_low} showcase cases. The first PINN converged to "
                    "fluid at rest. The stage five rebuild ended in a uniform flow field, with a Cp error "
                    "of {gate_cp_T1}.",
                )
            ],
        },
    ),
    (
        "C",
        {
            "title": "The radial padding rule",
            "definition": "The FNO adds P zero rows to the radial direction before each Fourier transform. "
            "A rule gives P for each grid size. Two rules exist. The first keeps the padded "
            "span the same. The second keeps the Fourier period the same.",
            "relations": [E["padding_rule"], E["period_rule"]],
            "variables": [
                ("N_J", "radial size of the grid", "nj"),
                ("P", "number of padding rows", "radial_pad"),
            ],
            "slides": ["Two padding rules", "The padding row"],
            "record": "repredict",
            "qa": [
                (
                    "Which rule does the design use now?",
                    "The first rule. It gives {rows_now} rows on the 256x97 grid. The second rule gave "
                    "{rows_before} rows.",
                ),
                (
                    "Did you train the models again?",
                    "No. Both rules use the same number of rows on the training grid. I re-evaluated the "
                    "trained models with the new rule.",
                ),
            ],
        },
    ),
    (
        "C",
        {
            "title": "The transfer error",
            "definition": "The transfer error is the difference between the answer on the fine grid, at "
            "the nodes that both grids share, and the answer on the coarse training grid.",
            "relations": [E["transfer_error"]],
            "variables": [
                ("u_fine", "answer on 256x97, sampled at every second node", "q_fine"),
                ("u_coarse", "answer on 128x49", "q_coarse"),
            ],
            "slides": ["The resolution problem", "The padding row"],
            "record": "runs",
            "qa": [
                (
                    "How large is the transfer error?",
                    "It was {transfer17} with the old rule and is {transfer16} with the new rule. The "
                    "sweep minimum lies at {sweep_min_rows} rows.",
                ),
                (
                    "Does training create the minimum?",
                    "No. An untrained network has its minimum at {untrained_vertex} rows.",
                ),
            ],
        },
    ),
    (
        "D",
        {
            "title": "The drag offset",
            "definition": "The drag offset is the drag on the fine grid minus the drag of the same model "
            "on its own coarse grid. It needs no truth. It is nearly linear in the number "
            "of padding rows.",
            "relations": [E["drag_offset"], r"\Delta C_D(P) \approx a + b\,P,\qquad P^{*} = -\dfrac{a}{b}"],
            "variables": [
                ("P", "number of padding rows", "rows"),
                ("b", "slope in counts per row", "slope_counts_per_row"),
                ("P*", "row count where the offset is zero", "crossing_rows"),
            ],
            "slides": ["The drag offset"],
            "record": "drag",
            "qa": [
                (
                    "Why can no row count remove the offset?",
                    "The offset crosses zero at {cross_val} rows on validation cases and {cross_test} "
                    "rows on test cases. Both lie between two whole numbers.",
                ),
                (
                    "What is the median drag error on the test cases?",
                    "It is {drag_med_17} with {rows_before} rows and {drag_med_16} with {rows_now} rows. "
                    "The own-grid median is {drag_med_128}.",
                ),
            ],
        },
    ),
    (
        "D",
        {
            "title": "Where the change acts",
            "definition": "The change in wall pressure from one padding row concentrates at the leading "
            "and trailing edges. It follows the radial pressure gradient of the network at "
            "the wall. One reading is a small radial shift of the field.",
            "relations": [r"\delta q \approx b\,\dfrac{\partial q}{\partial j}"],
            "variables": [
                (r"\delta q", "change of a flow variable between the two row counts", "delta"),
                (
                    "b",
                    "shift in rows, the same for every variable if the reading holds",
                    "shift_fit",
                ),
            ],
            "slides": ["Where the change acts"],
            "record": "locate",
            "qa": [
                (
                    "How much of the change sits at the edges?",
                    "The edge regions hold {ends_nodes} of the wall nodes and {ends_share} of the change.",
                ),
                (
                    "Is the radial shift confirmed?",
                    "The fitted shift for pressure is {shift_b_p}. R squared is {shift_r2_p}. The "
                    "word PENDING means the record does not exist yet.",
                ),
            ],
        },
    ),
]

REFERENCES = [
    "Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart and A. Anandkumar. "
    "Fourier neural operator for parametric partial differential equations. "
    "International Conference on Learning Representations, 2021.",
    "M. Raissi, P. Perdikaris and G. E. Karniadakis. Physics-informed neural networks: a deep learning "
    "framework for solving forward and inverse problems involving nonlinear partial differential "
    "equations. Journal of Computational Physics, 378:686-707, 2019.",
    "T. D. Economon, F. Palacios, S. R. Copeland, T. W. Lukaczyk and J. J. Alonso. SU2: an open-source "
    "suite for multiphysics simulation and design. AIAA Journal, 54(3):828-846, 2016.",
    "L. Sirovich. Turbulence and the dynamics of coherent structures. Quarterly of Applied "
    "Mathematics, 45(3):561-571, 1987.",
    "S. Wassing, S. Langer and P. Bekemeyer. Physics-informed neural networks for transonic flows "
    "around an airfoil. arXiv:2408.17364, 2025.",
    "J. C. Vassberg and A. Jameson. In pursuit of grid convergence for two-dimensional Euler "
    "solutions. Journal of Aircraft, 47(4):1152-1166, 2010.",
]

RUN_PLAN = [
    (
        "The study and its scorer",
        ["The question", "The data", "The scorer and the floor", "Predictions before results"],
        "Say first: four methods, one scorer, and every error as a multiple of the floor.",
    ),
    (
        "The results",
        ["Accuracy by method", "Cost and break-even", "Data efficiency", "Where the PINN failed"],
        "Say first: the FNO is level with POD on easy cases, and the break-even is {be_fno} cases.",
    ),
    (
        "The padding story",
        ["The resolution problem", "The padding row", "The drag offset", "Where the change acts"],
        "Say first: one padding row moved the transfer error from {transfer17} to {transfer16}.",
    ),
    (
        "The close",
        ["What to take away"],
        "Say first: test every change of resolution, and open a backup only when asked.",
    ),
]


def equation_slides():
    """Inline LaTeX the guide adds, by entry (the slide equations are listed by the build)."""
    out = []
    for _, e in ENTRIES:
        for r in e["relations"]:
            if r not in E.values():
                out.append((e["title"], r))
    return out


def _slides_text(titles, by_title):
    nums = sorted(by_title[t] for t in titles)
    return ("Slide " if len(nums) == 1 else "Slides ") + ", ".join(map(str, nums))


def make_guide(V, report, slides, divider, by_title, record_words, fill):
    esc = html.escape
    mins = {s.title: s.minutes for s in slides if s.minutes}
    out = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        "<title>Study guide</title>",
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<style>body{font-family:Arial,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;"
        "line-height:1.5;color:#0b0b0b}h1,h2,h3{line-height:1.2}table{border-collapse:collapse}"
        "td,th{border:1px solid #c3c2b7;padding:0.3rem 0.6rem;text-align:left}"
        "details{margin:0.5rem 0}.record{color:#52514e}</style>",
        "<script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']]}};</script>",
        f'<script async src="{MATHJAX}"></script>',
        "</head>",
        "<body>",
        "<h1>Study guide</h1>",
        "<p>This page is generated from the outline and the records. Do not edit it.</p>",
        '<nav aria-label="Contents"><ol>',
    ]
    part_names = {
        "A": "The study and its scorer",
        "B": "The methods",
        "C": "The resolution transfer",
        "D": "The drag offset",
    }
    for k, name in part_names.items():
        out.append(f'<li><a href="#part-{k.lower()}">{esc(name)}</a></li>')
    out += [
        '<li><a href="#plan">Run-through plan</a></li>',
        '<li><a href="#references">References</a></li>',
        "</ol></nav>",
    ]
    n = 0
    for k, name in part_names.items():
        out += [f'<section id="part-{k.lower()}">', f"<h2>{esc(name)}</h2>"]
        for key, e in ENTRIES:
            if key != k:
                continue
            n += 1

            def ft(t):
                return esc(fill(t, V, by_title))

            out += [
                f'<article id="entry-{n}">',
                f"<h3>{n}. {esc(e['title'])}</h3>",
                f"<p><strong>Definition.</strong> {ft(e['definition'])}</p>",
                "<p><strong>Key relations.</strong></p>",
                "<ul>",
            ]
            out += [f"<li>\\({esc(r)}\\)</li>" for r in e["relations"]]
            out += [
                "</ul>",
                "<table><thead><tr><th>Variable</th><th>Meaning</th><th>Code name</th>"
                "</tr></thead><tbody>",
            ]
            out += [
                f"<tr><td>\\({esc(s)}\\)</td><td>{esc(m)}</td><td><code>{esc(c)}</code></td></tr>"
                for s, m, c in e["variables"]
            ]
            out += [
                "</tbody></table>",
                f"<p><strong>In the talk.</strong> {_slides_text(e['slides'], by_title)}.</p>",
                f'<p class="record"><strong>Record.</strong> {esc(record_words[e["record"]])}.</p>',
                "<details><summary>Interview questions</summary>",
            ]
            for q, a in e["qa"]:
                out += [f"<p><strong>{esc(q)}</strong></p>", f"<p>{ft(a)}</p>"]
            out += ["</details>", "</article>"]
        out.append("</section>")
    out += [
        '<section id="plan">',
        "<h2>Run-through plan</h2>",
        "<table><thead><tr><th>Part</th>"
        "<th>Slides</th><th>Minutes</th><th>What to say first</th></tr></thead><tbody>",
    ]
    for part, titles, first in RUN_PLAN:
        out.append(
            f"<tr><td>{esc(part)}</td><td>{_slides_text(titles, by_title)}</td>"
            f"<td>{sum(mins[t] for t in titles)}</td><td>{esc(fill(first, V, by_title))}</td></tr>"
        )
    out += [
        "</tbody></table>",
        "</section>",
        '<section id="references">',
        "<h2>References</h2>",
        "<ol>",
    ]
    out += [f"<li>{esc(r)}</li>" for r in REFERENCES]
    out += ["</ol>", "</section>", "</body>", "</html>"]
    return "\n".join(out) + "\n"
