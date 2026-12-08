# ruff: noqa: E501
"""The talk build: the outline parses in order, every number comes from a record (checked by a second
route), PENDING appears for a missing record, no private name or writing-rule break reaches any text,
the deck follows the outline, and the committed build files are not stale."""

import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "talk"))

pptx = pytest.importorskip("pptx")

import build_talk as bt  # noqa: E402
import checks  # noqa: E402
import values as vals  # noqa: E402

COMMITTED = ROOT / "docs/talk/build"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("talk")
    return out, bt.build_all(ROOT, out)


def _deck_text(path):
    from pptx import Presentation

    prs = Presentation(path)
    rows = []
    for s in prs.slides:
        t = []
        for sh in s.shapes:
            if sh.has_text_frame:
                t += [p.text for p in sh.text_frame.paragraphs]
            if sh.has_table:
                t += [c.text for r in sh.table.rows for c in r.cells]
        rows.append((t, s.notes_slide.notes_text_frame.text))
    return rows


# ---------------------------------------------------------------- the outline


def test_outline_order_and_times():
    slides, divider = bt.parse_outline(bt.OUTLINE.read_text())
    main = [s for s in slides if not s.backup]
    assert [s.num for s in main] == list(range(1, len(main) + 1))
    assert divider == len(main) + 1 and slides[len(main)].num == divider + 1
    assert [s.start for s in main] == list(np.cumsum([0] + [s.minutes for s in main])[:-1])
    assert bt.hand_digits(slides) == []


def test_a_typed_digit_or_missing_placeholder_fails_the_build(tmp_path):
    text = bt.OUTLINE.read_text()
    bad = tmp_path / "o.md"
    bad.write_text(text.replace("{fno_r_sub:say} times the floor. POD", "2.1 times the floor. POD", 1))
    with pytest.raises(bt.BuildError, match="typed digit"):
        bt.build_all(ROOT, tmp_path / "b1", bad)
    bad.write_text(text.replace("{be_fno}", "{no_such_value}", 1))
    with pytest.raises(bt.BuildError, match="no definition"):
        bt.build_all(ROOT, tmp_path / "b2", bad)
    assert not (tmp_path / "b2" / "transcript.md").exists()


def test_checks_catch_what_they_should():
    assert checks.name_problems("see results/s4/scores.json and test_in-0004")
    assert checks.name_problems("mail me at someone@example.org")
    assert checks.name_problems("written by Eder Sousa")
    assert not checks.name_problems("SU2 results gave 1,084 cases; n/a")
    long = "This sentence has " + "word " * 25 + "end."
    assert any("words" in p for p in checks.ste_problems(long))
    assert any("passive" in p for p in checks.ste_problems("The model was trained by me."))
    assert any("sentences" in p for p in checks.ste_problems(" ".join(["It runs."] * 7)))
    assert any("banned" in p for p in checks.ste_problems("We compute the error."))
    assert not checks.ste_problems("The FNO scores 2.1 times the floor. POD scores 2.1 times.")


# ---------------------------------------------------------------- the values


def _rows(scores, **kw):
    return [r for r in scores["rows"] if all(r[k] == v for k, v in kw.items())]


def test_key_values_by_a_second_route():
    V, _ = vals.build_values(ROOT)
    s = json.loads((ROOT / "results/s4/scores.json").read_text())
    fl = np.mean(
        [
            r["score"]["near_field_rel_l2"]
            for r in _rows(s, method="su2-256x97", split="test_in", regime="subcritical")
        ]
    )
    fno = np.mean(
        [
            r["score"]["near_field_rel_l2"]
            for r in _rows(
                s, tag="fno-n896-s0", grid="256x97", split="test_in", regime="subcritical"
            )
        ]
    )
    assert V["fno_r_sub"].text == f"{fno / fl:.1f}x"
    c = json.loads((ROOT / "results/s4/costs.json").read_text())["costs"]
    n = 1
    while c["fno"]["fixed"] + c["fno"]["per"] * n >= c["su2"]["per_cpu"] * n:
        n += 1
    assert V["be_fno"].text == f"{n:,}"
    run = next(
        r
        for r in json.loads((ROOT / "results/s2/runs.json").read_text())
        if r["tag"] == "fno-n896-s0"
    )
    assert V["transfer16"].text == f"{run['transfer_val_rel_l2']:.3f}"
    assert V["transfer17"].text == f"{run['transfer_val_rel_l2_rows17']:.3f}"
    r = _rows(s, tag="pinn-nokutta-test_in-0022", grid="256x97")[0]["score"]
    low = 100 * (r["cl_true"] - (r["cl_true"] + r["cl_err"])) / r["cl_true"]
    assert V["lift_low_nokutta"].text == f"{low:.0f} %"
    d = json.loads((ROOT / "results/fno_drag/drag.json").read_text())["records"][0]["_offsets"]
    cr = [16 - a / (b - a) for a, b in zip(d["16"], d["17"])]
    assert V["cross_val"].text == f"{np.median(cr):.2f}"


def test_a_missing_record_gives_pending_and_nothing_else(tmp_path):
    V, rep = vals.build_values(tmp_path)  # no records at all
    assert all(v.pending and v.text == "PENDING" and v.raw is None for v in V.values())
    assert all(st == "PENDING" for _, st in rep.values())
    V, rep = vals.build_values(ROOT)
    shift_recorded = "shift" in json.loads((ROOT / "results/fno_drag/locate.json").read_text())[
        "records"
    ][0]
    assert V["shift_b_p"].pending == (not shift_recorded)
    assert not V["fno_r_sub"].pending
    if not shift_recorded:
        assert not any(ch.isdigit() for ch in V["shift_b_p"].text)


def test_the_loader_refuses_an_undeclared_record():
    L = vals.Loader(ROOT, {"costs"})
    with pytest.raises(KeyError):
        L("scores")


def test_claims_the_notes_make_hold_in_the_records():
    V, _ = vals.build_values(ROOT)

    def r(k):
        return V[k].raw

    assert abs(r("fno_r_sub") - r("pod_r_sub")) <= 0.15  # "level"
    assert r("fno_r_sup") < r("pod_r_sup")
    assert r("de_fno_x_512") > r("de_fno_x_896") and r("de_fno_x_896") < r("de_pod_x_896")
    assert r("fno_r_sub") < r("fno17_r_sub") and r("transfer16") < r("transfer17")
    assert r("missed_16") == 0 and r("missed_17") > 0
    assert r("sweep_min_rows") == r("rows_now")
    assert r("layer_const_16") < r("layer_const_17")
    assert r("drag_med_16") < 0 < r("drag_med_17")
    assert r("avg_nf_sub") > r("val_nf16_sub")
    assert r("sweep_transfer_16") < r("sweep_transfer_15")
    assert r("sweep_transfer_16") < r("sweep_transfer_17")
    assert V["gate_pass_T1"].text == "no"


# ---------------------------------------------------------------- the deck and its texts


def test_deck_follows_the_outline_and_text_rules(built):
    out, res = built
    slides, divider = res["slides"], res["divider"]
    rows = _deck_text(out / "deck.pptx")
    assert len(rows) == len(slides) + 1
    order = (
        [s.num for s in slides if s.num < divider]
        + [divider]
        + [s.num for s in slides if s.num > divider]
    )
    for (text, notes), num in zip(rows, order):
        assert str(num) in text  # the slide shows its number, and only its number
        for t in text:
            assert not checks.name_problems(t)
        for para in notes.split("\n\n"):
            assert not checks.name_problems(para) and not checks.ste_problems(para)
    titles = {s.num: s.title for s in slides}
    assert all(titles[n] in t for (t, _), n in zip(rows, order) if n in titles)
    assert rows[divider - 1][0][0] == "Backup"


def test_no_text_below_12_points(built):
    from pptx import Presentation

    out, _ = built
    for s in Presentation(out / "deck.pptx").slides:
        for sh in s.shapes:
            frames = [sh.text_frame] if sh.has_text_frame else []
            if sh.has_table:
                frames += [c.text_frame for r in sh.table.rows for c in r.cells]
            for tf in frames:
                for p in tf.paragraphs:
                    for r in p.runs:
                        assert r.font.size is not None and r.font.size.pt >= 12


def test_tables_equal_their_records(built):
    from pptx import Presentation

    out, res = built
    V, _ = vals.build_values(ROOT)
    prs = Presentation(out / "deck.pptx")
    names = {
        "Accuracy by method": "main_results",
        "Data efficiency": "data_efficiency",
        "The padding row": "padding_rows",
        "The drag offset": "drag_medians",
        "Predictions before results": "predictions",
        "The stage five gate": "gate",
    }
    by_title = {s.title: s.num for s in res["slides"]}
    for title, name in names.items():
        pos = by_title[title] - 1  # the divider has a number, so position is number minus one
        tbl = next(sh.table for sh in prs.slides[pos].shapes if sh.has_table)
        header, rows = vals.table_rows(name, V)
        assert [[c.text for c in r.cells] for r in tbl.rows] == [header] + rows


def test_the_main_slides_keep_tables_short(built):
    from pptx import Presentation

    out, res = built
    for i, sl in enumerate(Presentation(out / "deck.pptx").slides, 1):
        if i < res["divider"]:
            for sh in sl.shapes:
                if sh.has_table:
                    assert len(sh.table.rows) <= 12


def test_podcast_and_transcript(built):
    out, res = built
    pod = (out / "podcast.md").read_text()
    for line in pod.splitlines():
        assert len(line) <= 300 or line.startswith("|")
    assert "## Sources" in pod and "## Rounding" in pod
    assert "| 1,100 | " in pod  # the break-even, spoken to two figures, with its exact value
    tr = (out / "transcript.md").read_text()
    n = res["divider"]
    assert f"## Slide {n}: Backup" in tr and "Do not edit it" in tr
    n_back = len([s for s in res["slides"] if s.backup])
    assert re.findall(r"^## Slide (\d+):", tr, re.M) == [str(i) for i in range(1, n + n_back + 1)]
    assert "*0:00 to 0:01*" in tr


def test_equations_are_listed_with_their_slides(built):
    out, res = built
    eq = (out / "equations.md").read_text()
    by_title = {s.title: s.num for s in res["slides"]}
    assert "| break_even | `n^{*}" in eq and str(by_title["Cost and break-even"]) in eq
    table = [ln for ln in eq.splitlines() if ln.startswith("| ") and "`" in ln]
    assert len(table) == 7 and all(ln.split("|")[3].strip() != "none" for ln in table)


class _Nest(HTMLParser):
    VOID = {"meta", "br", "hr", "img", "link", "input"}

    def __init__(self):
        super().__init__()
        self.stack, self.ids, self.hrefs, self.errors = [], set(), [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        if tag == "a" and a.get("href", "").startswith("#"):
            self.hrefs.append(a["href"][1:])
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> after {self.stack[-3:]}")
        else:
            self.stack.pop()


def test_study_guide_is_valid_and_complete(built):
    out, _ = built
    text = (out / "study_guide.html").read_text()
    p = _Nest()
    p.feed(text)
    assert p.errors == [] and p.stack == []
    assert set(p.hrefs) <= p.ids and p.hrefs
    assert text.count("<details>") == text.count("</details>") >= 10
    for part in (
        "In the talk",
        "Interview questions",
        "Definition",
        "Key relations",
        "Run-through plan",
        "References",
    ):
        assert part in text
    assert "mathjax" in text.lower() and text.count("\\(") >= 20
    body = re.sub(r"<(script|style)\b.*?</\1>", "", text, flags=re.S)
    assert not checks.name_problems(body, strict=False)


def test_committed_build_is_not_stale(built):
    out, _ = built
    for name in ("transcript.md", "podcast.md", "study_guide.html", "equations.md", "status.md"):
        assert (COMMITTED / name).read_text() == (out / name).read_text(), (
            f"{name} is stale: rebuild"
        )
    assert _deck_text(COMMITTED / "deck.pptx") == _deck_text(out / "deck.pptx")
