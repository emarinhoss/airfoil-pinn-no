# ruff: noqa: E501
"""Every number in the talk comes from here: one function, `build_values`, that reads the record files
and returns {placeholder name: Value}. A value whose record is missing or lacks the field it needs
is the word PENDING, with no number. Each value names the records it reads (the `@value` call), and
the loader refuses any other record."""

import json
import math
from pathlib import Path

import numpy as np

PENDING = "PENDING"

RECORDS = {
    "scores": "results/s4/scores.json",
    "costs": "results/s4/costs.json",
    "runs": "results/s2/runs.json",
    "pod": "results/s2/pod.json",
    "pad16": "results/fno_pad16/scores.json",
    "sweep": "results/fno_lib/pad_sweep.json",
    "drag": "results/fno_drag/drag.json",
    "from_scores": "results/fno_drag/from_scores.json",
    "synthetic": "results/fno_drag/synthetic.json",
    "locate": "results/fno_drag/locate.json",
    "gate": "results/s5/gate.json",
    "camp_train": "results/s1/campaign_train.json",
    "camp_fine": "results/s1/campaign_fine.json",
    "repredict": "results/s2/repredict_2026-10-26.json",
}


class Value:
    """text: what a slide shows. raw: the exact number (None for PENDING). say: speaking precision."""

    def __init__(self, text, raw=None, say=None):
        self.text, self.raw, self.say = str(text), raw, say if say is not None else str(text)

    @property
    def pending(self):
        return self.text == PENDING

    def __format__(self, spec):
        if spec == "say":
            return self.say
        if spec == "raw":
            return PENDING if self.raw is None else repr(self.raw)
        return self.text

    def __str__(self):
        return self.text


def _sig(x, n=2):
    if x == 0:
        return "0"
    d = n - int(math.floor(math.log10(abs(x)))) - 1
    r = round(x, d)
    if abs(r) >= 1000:
        return f"{int(round(r)):,}"
    return f"{r:.{max(d, 0)}f}"


def num(x, dp=1, unit="", say_unit=None, sig=2):
    """A Value for a float shown to `dp` decimals, spoken to `sig` significant figures (as shown
    when the number is smaller than its precision)."""
    x = float(x)
    text = f"{x:,.{dp}f}"
    sp = text if abs(x) < 10**-dp else _sig(x, sig)
    return Value(text + unit, x, sp + (say_unit if say_unit is not None else unit))


class Loader:
    def __init__(self, root, allowed):
        self.root, self.allowed, self._cache = Path(root), allowed, {}

    def __call__(self, name):
        if name not in self.allowed:
            raise KeyError(f"value reads record {name!r} it did not declare")
        path = self.root / RECORDS[name]
        if not path.exists():
            raise FileNotFoundError(path)
        if name not in self._cache:
            self._cache[name] = json.loads(path.read_text())
        return self._cache[name]


_VALUES = {}


def value(name, *records):
    def deco(fn):
        _VALUES[name] = (fn, records)
        return fn

    return deco


def records_present(root):
    return {k: (Path(root) / v).exists() for k, v in RECORDS.items()}


# ---------------------------------------------------------------- helpers over the S4 records


def _group(scores, method, variant, grid, n, seed, split, regime):
    for g in scores["groups"]:
        if (g["method"], g["variant"], g["grid"], g["n_train"], g["seed"], g["split"], g["regime"]) == (
            method,
            variant,
            grid,
            n,
            seed,
            split,
            regime,
        ):
            return g
    raise KeyError((method, variant, grid, n, seed, split, regime))


def _floor(scores, split, regime):
    for g in scores["groups"]:
        if g["method"] == "su2-256x97" and g["split"] == split and g["regime"] == regime:
            return g
    raise KeyError((split, regime))


REGIMES = {
    "sub": ("test_in", "subcritical"),
    "sup": ("test_in", "supercritical"),
    "ext": ("test_ext", "supercritical"),
}


def _nf(scores, method, variant, grid, n, seed, key):
    split, regime = REGIMES[key]
    return _group(scores, method, variant, grid, n, seed, split, regime)["near_field_rel_l2_mean"]


def _ratio(scores, method, variant, grid, n, seed, key):
    split, regime = REGIMES[key]
    return (
        _nf(scores, method, variant, grid, n, seed, key)
        / _floor(scores, split, regime)["near_field_rel_l2_mean"]
    )


def _test_in_mean(rows, pick):
    v = [
        r["score"]["near_field_rel_l2"]
        for r in rows
        if r["split"] == "test_in" and r["grid"] == "256x97" and pick(r)
    ]
    return float(np.mean(v)), len(v)


# ---------------------------------------------------------------- the values


def build_values(root="."):
    """({name: Value}, {name: (records read, status)}). Missing records give PENDING."""
    out, report = {}, {}
    for name, (fn, recs) in _VALUES.items():
        try:
            v = fn(Loader(root, set(recs)))
        except (FileNotFoundError, KeyError, IndexError, TypeError, ValueError, StopIteration):
            v = Value(PENDING)
        out[name] = v
        report[name] = (recs, "PENDING" if v.pending else "ok")
    return out, report


@value("n_cases_train", "camp_train")
def _(R):
    return num(R("camp_train")["converged"], 0)


@value("n_cases_requested", "camp_train")
def _(R):
    return num(R("camp_train")["requested"], 0)


@value("n_cases_not_converged", "camp_train")
def _(R):
    t = R("camp_train")
    return num(t["requested"] - t["converged"], 0)


@value("n_cases_fine", "camp_fine")
def _(R):
    return num(R("camp_fine")["converged"], 0)


@value("campaign_cpu_hours", "camp_train", "camp_fine")
def _(R):
    return num(
        (R("camp_train")["cpu_s_sum"] + R("camp_fine")["cpu_s_sum"]) / 3600, 0, " hours", " hours"
    )


@value("su2_case_cpu_s", "costs")
def _(R):
    return num(R("costs")["costs"]["su2"]["per_cpu"], 0, " s")


@value("n_test_sub", "scores")
def _(R):
    return num(_floor(R("scores"), "test_in", "subcritical")["n_ok"], 0)


@value("n_test_sup", "scores")
def _(R):
    return num(_floor(R("scores"), "test_in", "supercritical")["n_ok"], 0)


@value("n_test_ext", "scores")
def _(R):
    return num(_floor(R("scores"), "test_ext", "supercritical")["n_ok"], 0)


for _k in REGIMES:

    @value(f"floor_nf_{_k}", "scores")
    def _(R, _k=_k):
        s, r = REGIMES[_k]
        return num(_floor(R("scores"), s, r)["near_field_rel_l2_mean"], 4)

    @value(f"fno_r_{_k}", "scores")
    def _(R, _k=_k):
        return num(_ratio(R("scores"), "fno", "", "256x97", 896, 0, _k), 1, "x", "")

    @value(f"fno128_r_{_k}", "scores")
    def _(R, _k=_k):
        return num(_ratio(R("scores"), "fno", "", "128x49", 896, 0, _k), 1, "x", "")

    @value(f"pod_r_{_k}", "scores")
    def _(R, _k=_k):
        return num(_ratio(R("scores"), "pod", "", "256x97", 896, 0, _k), 1, "x", "")

    @value(f"fno17_r_{_k}", "pad16")
    def _(R, _k=_k):
        s, r = REGIMES[_k]
        for x in R("pad16")["floor_ratios"]:
            if (x["variant"], x["grid"], x["n_train"], x["seed"], x["split"], x["regime"]) == (
                "s2",
                "256x97",
                896,
                0,
                s,
                r,
            ):
                return num(x["x_floor"], 1, "x", "")
        raise KeyError

    @value(f"fno_nf_{_k}", "scores")
    def _(R, _k=_k):
        return num(_nf(R("scores"), "fno", "", "256x97", 896, 0, _k), 4)

    @value(f"pod_nf_{_k}", "scores")
    def _(R, _k=_k):
        return num(_nf(R("scores"), "pod", "", "256x97", 896, 0, _k), 4)


@value("floor_r", "scores")
def _(R):
    f = _floor(R("scores"), "test_in", "subcritical")["near_field_rel_l2_mean"]
    return num(f / f, 1, "x", "")


@value("pod_fixed_hours", "costs")
def _(R):
    return num(R("costs")["costs"]["pod"]["fixed"] / 3600, 0, " hours", " hours")


@value("pinn_r_sub", "scores")
def _(R):
    s = R("scores")
    g = _group(s, "pinn", "pure", "256x97", 0, 0, "test_in", "subcritical")
    return num(
        g["near_field_rel_l2_mean"] / _floor(s, "test_in", "subcritical")["near_field_rel_l2_mean"],
        0,
        "x",
        "",
    )


@value("pinn_r_sup", "scores")
def _(R):
    s = R("scores")
    g = _group(s, "pinn", "pure", "256x97", 0, 0, "test_in", "supercritical")
    return num(
        g["near_field_rel_l2_mean"] / _floor(s, "test_in", "supercritical")["near_field_rel_l2_mean"],
        0,
        "x",
        "",
    )


def _pinn_lift_low(R, tag):
    rows = [r for r in R("scores")["rows"] if r["tag"] == tag and r["grid"] == "256x97"]
    sc = rows[0]["score"]
    return -sc["cl_err"] / sc["cl_true"] * 100


@value("lift_low_pure", "scores")
def _(R):
    return num(_pinn_lift_low(R, "pinn-pure-test_in-0022"), 0, " %", " percent")


@value("lift_low_nokutta", "scores")
def _(R):
    return num(_pinn_lift_low(R, "pinn-nokutta-test_in-0022"), 0, " %", " percent")


@value("pinn_cases_lift_low", "scores")
def _(R):
    rows = [r for r in R("scores")["rows"] if r["tag"].startswith("pinn-pure-")]
    low = sum(1 for r in rows if r["score"]["cl_err"] < 0)
    return Value(f"{low} of {len(rows)}", low)


# costs and break-even
def _be(c, key):
    su2 = c["costs"]["su2"]["per_cpu"]
    return math.ceil(c["costs"][key]["fixed"] / (su2 - c["costs"][key]["per"]))


@value("be_fno", "costs")
def _(R):
    return num(_be(R("costs"), "fno"), 0)


@value("be_pod", "costs")
def _(R):
    return num(_be(R("costs"), "pod"), 0)


@value("fno_fixed_hours", "costs")
def _(R):
    return num(R("costs")["costs"]["fno"]["fixed"] / 3600, 0, " hours", " hours")


@value("campaign_896_hours", "costs")
def _(R):
    return num(R("costs")["campaign_cpu_s"]["896"] / 3600, 0, " hours", " hours")


@value("fno_query_s", "costs")
def _(R):
    return num(R("costs")["costs"]["fno"]["per"], 3, " s", " seconds")


@value("pod_query_s", "costs")
def _(R):
    return num(R("costs")["costs"]["pod"]["per"], 3, " s", " seconds")


@value("pinn_hours", "costs")
def _(R):
    return num(R("costs")["costs"]["pinn"]["per_wall"] / 3600, 1, " hours", " hours")


@value("pinn_ratio_wall", "costs")
def _(R):
    c = R("costs")["costs"]
    return num(c["pinn"]["per_wall"] / c["su2"]["per_wall"], 1, "x", "")


@value("pinn_ratio_cpu", "costs")
def _(R):
    c = R("costs")["costs"]
    return num(c["pinn"]["per_cpu"] / c["su2"]["per_cpu"], 0, "x", "")


@value("pinn_ratio_phase", "costs")
def _(R):
    c = R("costs")["costs"]
    return num(c["pinn"]["per"] / c["su2"]["per_cpu"], 0, "x", "")


# data efficiency
def _de(R, n, which):
    s = R("scores")
    if which == "fno":
        v, _ = _test_in_mean(s["rows"], lambda r: r["tag"] == f"fno-n{n}-s0")
    elif which == "pod":
        v, _ = _test_in_mean(s["rows"], lambda r: r["tag"] == f"pod-n{n}")
    elif which == "fno17":
        v, _ = _test_in_mean(
            R("pad16")["rows"],
            lambda r: r["variant"] == "s2"
            and r["seed"] == 0
            and r["n_train"] == n
            and r["method"] == "fno",
        )
    else:
        v, _ = _test_in_mean(s["rows"], lambda r: r["method"] == "su2-256x97")
    return v


for _n in (64, 128, 256, 512, 896):
    for _w in ("fno", "pod", "fno17"):

        @value(f"de_{_w}_{_n}", "scores", "pad16")
        def _(R, _n=_n, _w=_w):
            return num(_de(R, _n, _w), 4)

        @value(f"de_{_w}_x_{_n}", "scores", "pad16")
        def _(R, _n=_n, _w=_w):
            return num(_de(R, _n, _w) / _de(R, _n, "floor"), 1, "x", "")


@value("de_floor", "scores")
def _(R):
    return num(_de(R, 0, "floor"), 4)


# resolution transfer
def _run(R, tag):
    return next(r for r in R("runs") if r["tag"] == tag)


@value("transfer17", "runs")
def _(R):
    return num(_run(R, "fno-n896-s0")["transfer_val_rel_l2_rows17"], 3)


@value("transfer16", "runs")
def _(R):
    return num(_run(R, "fno-n896-s0")["transfer_val_rel_l2"], 3)


@value("rows_now", "repredict")
def _(R):
    return num(R("repredict")["rows"], 0)


@value("rows_before", "repredict")
def _(R):
    return num(R("repredict")["rows_before"], 0)


def _sweep_group(R):
    return [r for r in R("sweep")["records"] if r["group"] == "S2 fno-n896"]


def _sweep_curve(R, key):
    g = _sweep_group(R)
    rows = sorted(int(k) for k in g[0]["rows"])
    return rows, np.array([np.mean([r["rows"][str(k)][key] for r in g]) for k in rows])


def _vertex(rows, v):
    """Where straight branches through the two points either side of the minimum meet."""
    k = int(np.argmin(v))
    if v[k - 1] < v[k + 1]:
        k -= 1
    sl, sr = v[k] - v[k - 1], v[k + 2] - v[k + 1]
    return float((v[k + 1] - v[k] + sl * rows[k] - sr * rows[k + 1]) / (sl - sr))


@value("sweep_min_rows", "sweep")
def _(R):
    rows, v = _sweep_curve(R, "transfer")
    return num(rows[int(np.argmin(v))], 0)


@value("sweep_vertex", "sweep")
def _(R):
    rows, v = _sweep_curve(R, "transfer")
    return num(_vertex(rows, v), 2, sig=3)


@value("sweep_n_models", "sweep")
def _(R):
    return num(len(_sweep_group(R)), 0)


for _r in (15, 16, 17, 18):

    @value(f"sweep_transfer_{_r}", "sweep")
    def _(R, _r=_r):
        rows, v = _sweep_curve(R, "transfer")
        return num(v[rows.index(_r)], 3)

    @value(f"sweep_nf_{_r}", "sweep")
    def _(R, _r=_r):
        rows, v = _sweep_curve(R, "near_field")
        return num(v[rows.index(_r)], 4)


def _syn(R, name, row):
    s = R("synthetic")
    return s["one_layer"][name][s["rows"].index(row)]


@value("layer_wrap_17", "synthetic")
def _(R):
    return num(_syn(R, "cos, smooth across the wrap", 17), 4)


@value("layer_wrap_16", "synthetic")
def _(R):
    return num(_syn(R, "cos, smooth across the wrap", 16), 4)


@value("layer_const_16", "synthetic")
def _(R):
    return num(_syn(R, "constant 1", 16), 4)


@value("layer_const_17", "synthetic")
def _(R):
    return num(_syn(R, "constant 1", 17), 4)


@value("untrained_vertex", "synthetic")
def _(R):
    s = R("synthetic")
    v = np.array(s["untrained_fno2d"]["spectral weights x50"])
    return num(_vertex(s["rows"], v), 2, sig=3)


# drag offset
def _fs(R, tag="fno-n896-s0", split="test_in"):
    return next(r for r in R("from_scores") if r["tag"] == tag and r["split"] == split)


@value("drag_med_17", "from_scores")
def _(R):
    return num(_fs(R)["median_17"], 0, " counts", " counts")


@value("drag_med_16", "from_scores")
def _(R):
    return num(_fs(R)["median_16"], 0, " counts", " counts")


@value("drag_med_128", "from_scores")
def _(R):
    return num(_fs(R)["median_128x49"], 1, " counts", " counts")


@value("drag_neg_16", "from_scores")
def _(R):
    f = _fs(R)
    return Value(f"{f['neg_16']} of {f['n']}", f["neg_16"])


@value("drag_neg_17", "from_scores")
def _(R):
    f = _fs(R)
    return Value(f"{f['neg_17']} of {f['n']}", f["neg_17"])


@value("cross_test", "from_scores")
def _(R):
    return num(_fs(R)["crossing_rows"]["median"], 2, sig=3)


@value("drag_step_test", "from_scores")
def _(R):
    return num(_fs(R)["slope_17_minus_16"]["median"], 0, " counts", " counts")


def _drag_rec(R, k=0):
    return R("drag")["records"][k]


@value("drag_slope_val", "drag")
def _(R):
    return num(
        _drag_rec(R)["fit"]["slope_counts_per_row"]["subcritical"]["median"], 0, " counts", " counts"
    )


@value("cross_val", "drag")
def _(R):
    r = _drag_rec(R)["_offsets"]
    o16, o17 = np.array(r["16"]), np.array(r["17"])
    return num(np.median(16 - o16 / (o17 - o16)), 2, sig=3)


@value("n_val", "drag")
def _(R):
    return num(_drag_rec(R)["n_val"], 0)


@value("off_12", "drag")
def _(R):
    return num(
        _drag_rec(R)["rows"]["12"]["drag_offset_mean"]["subcritical"], 0, " counts", " counts"
    )


@value("off_21", "drag")
def _(R):
    return num(
        _drag_rec(R)["rows"]["21"]["drag_offset_mean"]["subcritical"], 0, " counts", " counts"
    )


@value("le_drag", "drag")
def _(R):
    return num(
        _drag_rec(R)["change_16_to_17"]["by_region_mean"]["leading edge"], 0, " counts", " counts"
    )


@value("total_drag_change", "drag")
def _(R):
    return num(_drag_rec(R)["change_16_to_17"]["drag_counts_mean"], 0, " counts", " counts")


@value("le_cp_peak", "drag")
def _(R):
    c = _drag_rec(R)["change_16_to_17"]
    x = np.array(c["wall_x_mean"])
    d = np.array(c["wall_cp_mean_subcritical"])
    return num(d[x < 0.05].max(), 2)


@value("avg_nf_sub", "drag")
def _(R):
    return num(_drag_rec(R)["avg_16_17"]["near_field"]["subcritical"], 4)


@value("val_nf16_sub", "drag")
def _(R):
    return num(_drag_rec(R)["rows"]["16"]["near_field"]["subcritical"], 4)


@value("avg_drag_offset", "drag")
def _(R):
    return num(_drag_rec(R)["avg_16_17"]["drag_offset_mean"]["subcritical"], 1, " counts", " counts")


# where it acts
@value("r2_radial_slope", "locate")
def _(R):
    return num(R("locate")["records"][0]["r2_median"]["cp_off_wall"]["subcritical"], 2)


@value("r2_wall_cp", "locate")
def _(R):
    return num(R("locate")["records"][0]["r2_median"]["cp_wall"]["subcritical"], 2)


@value("ends_share", "locate")
def _(R):
    return num(
        R("locate")["records"][0]["ends_share_of_abs_change"]["median"] * 100, 0, " %", " percent"
    )


@value("ends_nodes", "locate")
def _(R):
    return num(
        R("locate")["records"][0]["ends_share_of_abs_change"]["share_of_wall_nodes"] * 100,
        0,
        " %",
        " percent",
    )


@value("shift_b_p", "locate")
def _(R):
    return num(R("locate")["records"][0]["shift"]["p"]["b_median"][0], 2, " rows", " rows")


@value("shift_r2_p", "locate")
def _(R):
    return num(R("locate")["records"][0]["shift"]["p"]["r2_median"][0], 2)


@value("shift_spread", "locate")
def _(R):
    sh = R("locate")["records"][0]["shift"]
    b = [sh[c]["b_median"][0] for c in ("rho", "u", "v", "p")]
    return num(max(b) - min(b), 2, " rows", " rows")


# shocks, seeds, loss B
@value("missed_17", "pad16")
def _(R):
    g = next(
        x
        for x in R("pad16")["shock_groups"]
        if (x["variant"], x["seed"], x["split"], x["grid"], x["n_train"])
        == ("s2", 0, "test_in", "256x97", 896)
    )
    return Value(f"{g['n_missed']} of {g['n_true_shocks']}", g["n_missed"])


@value("missed_16", "scores")
def _(R):
    g = next(
        x
        for x in R("scores")["shock_groups"]
        if (x["method"], x["variant"], x["seed"], x["split"], x["grid"], x["n_train"])
        == ("fno", "", 0, "test_in", "256x97", 896)
    )
    return Value(f"{g['n_missed']} of {g['n_true_shocks']}", g["n_missed"])


@value("seed_nf_min", "scores")
def _(R):
    v = [_nf(R("scores"), "fno", "", "256x97", 896, s, "sub") for s in range(3)]
    return num(min(v), 4)


@value("seed_nf_max", "scores")
def _(R):
    v = [_nf(R("scores"), "fno", "", "256x97", 896, s, "sub") for s in range(3)]
    return num(max(v), 4)


@value("lossb_nf_sub", "scores")
def _(R):
    return num(_nf(R("scores"), "fno", "lossB", "256x97", 896, 0, "sub"), 4)


# stage five gate
for _t in ("T1", "T2", "T3", "T4"):

    @value(f"gate_cp_{_t}", "gate")
    def _(R, _t=_t):
        return num(R("gate")["configs"][_t]["score"]["rmae"]["cp"] * 100, 1, " %", " percent")

    @value(f"gate_pass_{_t}", "gate")
    def _(R, _t=_t):
        return Value("yes" if R("gate")["configs"][_t]["score"]["passed"] else "no")

    @value(f"gate_evals_{_t}", "gate")
    def _(R, _t=_t):
        return num(R("gate")["configs"][_t]["func_evals"], 0)


@value("gate_floor_cp", "gate")
def _(R):
    return num(R("gate")["configs"]["T1"]["score"]["floor_rmae"]["cp"] * 100, 2, " %", " percent")


def table_rows(name, V):
    """The body tables: name -> (header, rows), each cell a string from V."""

    def g(k):
        return str(V[k])

    if name == "main_results":
        return (
            ["Method", "In range, subcritical", "In range, supercritical", "Extrapolation"],
            [
                ["SU2 at 256x97 (the floor)", g("floor_r"), g("floor_r"), g("floor_r")],
                [
                    f"FNO, 256x97, {g('rows_now')} padding rows",
                    g("fno_r_sub"),
                    g("fno_r_sup"),
                    g("fno_r_ext"),
                ],
                [
                    f"FNO, 256x97, {g('rows_before')} padding rows",
                    g("fno17_r_sub"),
                    g("fno17_r_sup"),
                    g("fno17_r_ext"),
                ],
                ["FNO, 128x49 (own grid)", g("fno128_r_sub"), g("fno128_r_sup"), g("fno128_r_ext")],
                ["POD, 256x97", g("pod_r_sub"), g("pod_r_sup"), g("pod_r_ext")],
                ["PINN, 256x97", g("pinn_r_sub"), g("pinn_r_sup"), "n/a"],
            ],
        )
    if name == "predictions":
        return (
            ["Prediction", "Outcome"],
            [
                [
                    "First: SU2 beats the PINN on cost per case by a wide margin",
                    f"Held on wall time ({g('pinn_ratio_wall')}). Not held on CPU time "
                    f"({g('pinn_ratio_cpu')}) or per phase ({g('pinn_ratio_phase')})",
                ],
                [
                    "Second: the FNO repays its training after about as many new cases as its campaign",
                    f"Held. It breaks even at {g('be_fno')} new cases",
                ],
                [
                    "Third: without the Kutta condition the PINN lift is wrong",
                    f"Partly. Lift is {g('lift_low_nokutta')} low without it and "
                    f"{g('lift_low_pure')} low with it",
                ],
            ],
        )
    if name == "costs":
        return (
            ["Method", "Fixed cost", "Cost per new case"],
            [
                ["SU2", "none", g("su2_case_cpu_s")],
                ["FNO", g("fno_fixed_hours"), g("fno_query_s")],
                ["POD", g("pod_fixed_hours"), g("pod_query_s")],
                ["PINN", "none", g("pinn_hours")],
            ],
        )
    if name == "data_efficiency":
        return (
            [
                "Training cases",
                f"FNO, {g('rows_now')} rows",
                f"FNO, {g('rows_before')} rows",
                "POD",
            ],
            [
                [str(n), f"{V[f'de_fno_x_{n}']}", f"{V[f'de_fno17_x_{n}']}", f"{V[f'de_pod_x_{n}']}"]
                for n in (64, 128, 256, 512, 896)
            ],
        )
    if name == "padding_rows":
        return (
            ["Padding rows", "Transfer error", "Near-field error"],
            [[str(r), g(f"sweep_transfer_{r}"), g(f"sweep_nf_{r}")] for r in (15, 16, 17, 18)],
        )
    if name == "drag_medians":
        return (
            ["Test cases, median drag error", "Value"],
            [
                [f"{g('rows_before')} padding rows, 256x97", g("drag_med_17")],
                [f"{g('rows_now')} padding rows, 256x97", g("drag_med_16")],
                ["Own 128x49 grid", g("drag_med_128")],
            ],
        )
    if name == "gate":
        return (
            ["Configuration", "Cp error", "Passed", "Function evaluations"],
            [
                [t, g(f"gate_cp_{t}"), g(f"gate_pass_{t}"), g(f"gate_evals_{t}")]
                for t in ("T1", "T2", "T3", "T4")
            ],
        )
    if name == "averaging":
        return (
            ["Prediction", "Near-field error, subcritical"],
            [
                [f"{g('rows_now')} padding rows", g("val_nf16_sub")],
                [
                    f"Mean of the {g('rows_now')}- and {g('rows_before')}-row predictions",
                    g("avg_nf_sub"),
                ],
            ],
        )
    raise KeyError(name)
