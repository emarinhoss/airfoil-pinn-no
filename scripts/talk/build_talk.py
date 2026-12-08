# ruff: noqa: E501
"""Build the talk from the outline and the records.

    python scripts/talk/build_talk.py [--root .] [--out docs/talk/build]

Reads docs/talk/outline.md, docs/talk/podcast_source.md and the record files, and writes the deck, the
transcript, the podcast script, the study guide, the equation list and a status note into the output
folder. The build fails, and writes nothing, if a placeholder has no definition, a text shows a
private name, path or id, a note breaks the writing rules, or a digit was typed by hand.
"""

import argparse
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import checks  # noqa: E402
import figures  # noqa: E402
import guide  # noqa: E402
import values as vals  # noqa: E402

ROOT = HERE.parents[1]
OUTLINE = ROOT / "docs/talk/outline.md"
PODCAST = ROOT / "docs/talk/podcast_source.md"
BUILD = ROOT / "docs/talk/build"

RECORD_WORDS = {
    "scores": "the head-to-head scores record",
    "costs": "the cost record",
    "runs": "the neural operator training record",
    "pod": "the linear model record",
    "pad16": "the rescored padding record",
    "sweep": "the padding sweep record",
    "drag": "the drag offset record",
    "from_scores": "the test drag record",
    "synthetic": "the one-layer and untrained network record",
    "locate": "the edge location record",
    "gate": "the stage five gate record",
    "camp_train": "the training campaign record",
    "camp_fine": "the fine grid campaign record",
    "repredict": "the re-prediction record",
}


class BuildError(Exception):
    pass


# ---------------------------------------------------------------- the outline


class Slide:
    def __init__(self, num, title, start, minutes, backup):
        self.num, self.title, self.start, self.minutes, self.backup = (
            num,
            title,
            start,
            minutes,
            backup,
        )
        self.message, self.body, self.notes = "", [], []

    @property
    def span(self):
        if self.start is None:
            return None
        return f"{_hm(self.start)} to {_hm(self.start + self.minutes)}"


def _hm(m):
    return f"{m // 60}:{m % 60:02d}"


HEAD = re.compile(r"^### (\d+)\. (.+?)(?: \((\d+):(\d\d), (\d+) min\))?\s*$")


def parse_outline(text):
    """-> (slides, divider number). Fails if the numbers or the times do not run in order."""
    slides, cur, section, field = [], None, None, None
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip().lower()
            cur = None
            continue
        m = HEAD.match(line)
        if m and section in ("main", "backup"):
            n, title, h, mm, mins = m.groups()
            cur = Slide(
                int(n),
                title.strip(),
                int(h) * 60 + int(mm) if h else None,
                int(mins) if mins else None,
                section == "backup",
            )
            slides.append(cur)
            field = None
            continue
        if cur is None:
            continue
        if line.startswith("**Message:**"):
            field, cur.message = "message", line[len("**Message:**") :].strip()
        elif line.startswith("**Body:**"):
            field = "body"
        elif line.startswith("**Presenter notes:**"):
            field = "notes"
            cur.notes.append("")
        elif field == "message" and line.strip():
            cur.message += " " + line.strip()
        elif field == "body" and line.strip():
            if line.startswith(("- ", "[", "Q:", "Source:")):
                cur.body.append(line.strip())
            else:
                cur.body[-1] += " " + line.strip()
        elif field == "notes":
            if not line.strip():
                if cur.notes and cur.notes[-1]:
                    cur.notes.append("")
            else:
                cur.notes[-1] = (cur.notes[-1] + " " + line.strip()).strip()
    for s in slides:
        s.notes = [p for p in s.notes if p]
    main = [s for s in slides if not s.backup]
    back = [s for s in slides if s.backup]
    if [s.num for s in main] != list(range(1, len(main) + 1)):
        raise BuildError("main slide numbers do not run from 1 without gaps")
    divider = len(main) + 1
    if [s.num for s in back] != list(range(divider + 1, divider + 1 + len(back))):
        raise BuildError("backup slide numbers do not follow the divider without gaps")
    t = 0
    for s in main:
        if s.start != t:
            raise BuildError(f"slide {s.num} starts at {_hm(s.start)}, expected {_hm(t)}")
        t += s.minutes
    titles = [s.title for s in slides]
    if len(set(titles)) != len(titles):
        raise BuildError("two slides have the same title")
    return slides, divider


PLACEHOLDER = re.compile(r"\{(slide:[^}]+|[A-Za-z_0-9]+(?::(?:say|raw))?)\}")


def fill(text, V, by_title):
    def rep(m):
        tok = m.group(1)
        if tok.startswith("slide:"):
            title = tok[6:]
            if title not in by_title:
                raise BuildError(f"placeholder {{{tok}}} names no slide")
            return str(by_title[title])
        name, _, spec = tok.partition(":")
        if name not in V:
            raise BuildError(f"placeholder {{{tok}}} has no definition")
        return format(V[name], spec)

    return PLACEHOLDER.sub(rep, text)


def hand_digits(slides):
    """Digits typed by hand in a message, body or note, outside a placeholder or a grid size."""
    bad = []
    for s in slides:
        for where, text in (
            [("message", s.message)] + [("body", b) for b in s.body] + [("notes", p) for p in s.notes]
        ):
            t = PLACEHOLDER.sub("", text)
            t = re.sub(r"\b\d+x\d+\b", "", t)
            t = t.replace("SU2", "")
            if re.search(r"\d", t):
                bad.append(f"slide {s.num} {where}: {text[:70]}")
    return bad


def parse_body(slide, V, by_title):
    items = []
    for line in slide.body:
        if line.startswith("Source:"):
            continue
        m = re.match(r"^\[(table|figure|equation): ([a-z_0-9]+)\]$", line)
        if m:
            items.append((m.group(1), m.group(2)))
        elif line.startswith("Q:"):
            q, _, title = line[2:].partition("=>")
            title = title.strip()
            if title not in by_title:
                raise BuildError(f"question names no slide: {title}")
            items.append(("q", q.strip(), by_title[title]))
        elif line.startswith("- "):
            items.append(("bullet", fill(line[2:], V, by_title)))
        else:
            raise BuildError(f"slide {slide.num}: body line not understood: {line}")
    return items


# ---------------------------------------------------------------- the deck

DIVIDER_NOTES = [
    "This is the backup section. I open a slide here only when a question asks for it. The questions "
    "table on the last main slide lists the likely questions and the slide that answers each one."
]


def make_deck(slides, divider, V, status, root, figdir, out_path):
    from lxml import etree
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.oxml.ns import qn
    from pptx.util import Inches, Pt

    INK = RGBColor(0x0B, 0x0B, 0x0B)
    MUTED = RGBColor(0x52, 0x51, 0x4E)
    BLUE = RGBColor(0x2A, 0x78, 0xD6)
    by_title = {s.title: s.num for s in slides}
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    texts = {}
    figtexts = []
    eq_slides = {}

    def box(slide, x, y, w, h):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.05)
        tf.margin_top = tf.margin_bottom = Inches(0.03)
        return tb, tf

    def run(par, text, pt, bold=False, color=INK):
        r = par.add_run()
        r.text = text
        r.font.size, r.font.bold, r.font.name = Pt(pt), bold, "Arial"
        r.font.color.rgb = color
        return r

    def lines(text, width, pt):
        cpl = max(1, int(width * 72 / (pt * 0.5)))
        return max(1, math.ceil(len(text) / cpl))

    def add_bullets(slide, items, x, y, w, h, shown):
        for pt in (26, 24, 22, 20, 18, 16, 14, 12):
            need = sum(lines(t, w - 0.3, pt) * pt * 1.3 / 72 + 0.12 for t in items)
            if need <= h or pt == 12:
                break
        _, tf = box(slide, x, y, w, max(need, 0.4))
        for k, t in enumerate(items):
            par = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            par.space_after = Pt(6)
            ppr = par._p.get_or_add_pPr()
            ppr.set("marL", str(int(Inches(0.3))))
            ppr.set("indent", str(-int(Inches(0.3))))
            bu = etree.SubElement(ppr, qn("a:buChar"))
            bu.set("char", "•")
            run(par, t, pt)
            shown.append(t)
        return y + need

    def add_table(slide, header, rows, x, y, w, shown, max_h):
        weights = [
            min(40, max(8, max(len(c) for c in [header[j]] + [r[j] for r in rows])))
            for j in range(len(header))
        ]
        tot = sum(weights)
        widths = [w * wt / tot for wt in weights]
        for pt in (16, 14, 12):
            heights = [
                max(lines(c, widths[j] - 0.2, pt) for j, c in enumerate(r)) * pt * 1.25 / 72 + 0.14
                for r in [header] + rows
            ]
            if sum(heights) <= max_h or pt == 12:
                break
        gt = slide.shapes.add_table(
            len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w), Inches(sum(heights))
        )
        tbl = gt.table
        for j, wd in enumerate(widths):
            tbl.columns[j].width = Inches(wd)
        for i, r in enumerate([header] + rows):
            tbl.rows[i].height = Inches(heights[i])
            for j, c in enumerate(r):
                cell = tbl.cell(i, j)
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = cell.text_frame
                tf.word_wrap = True
                run(
                    tf.paragraphs[0],
                    c,
                    pt,
                    bold=(i == 0),
                    color=RGBColor(255, 255, 255) if i == 0 else INK,
                )
                shown.append(c)
        return y + sum(heights)

    def add_picture(slide, path, x, y, max_w, max_h):
        from PIL import Image

        wpx, hpx = Image.open(path).size
        sc = min(
            max_w / (wpx / figures.DPI), max_h / (hpx / figures.DPI), 1.0 if "eq_" in str(path) else 9
        )
        w, h = wpx / figures.DPI * sc, hpx / figures.DPI * sc
        slide.shapes.add_picture(
            str(path), Inches(x + (max_w - w) / 2), Inches(y), Inches(w), Inches(h)
        )
        return y + h

    def number(slide, num, shown):
        _, tf = box(slide, 12.0, 6.95, 0.8, 0.4)
        tf.paragraphs[0].alignment = PP_ALIGN.RIGHT
        run(tf.paragraphs[0], str(num), 12, color=MUTED)
        shown.append(str(num))

    def frame(slide, s, message, shown):
        _, tf = box(slide, 0.6, 0.3, 12.1, 0.8)
        run(tf.paragraphs[0], s.title, 30, bold=True)
        shown.append(s.title)
        _, tf = box(slide, 0.6, 1.1, 12.1, 0.7)
        run(tf.paragraphs[0], message, 18, color=MUTED)
        shown.append(message)
        number(slide, s.num, shown)

    def notes(slide, paras):
        slide.notes_slide.notes_text_frame.text = "\n\n".join(paras)

    for s in slides:
        if s.num == divider + 1:  # the divider comes before the first backup
            slide = prs.slides.add_slide(blank)
            shown = []
            _, tf = box(slide, 0.6, 2.8, 12.1, 1.4)
            tf.paragraphs[0].alignment = PP_ALIGN.CENTER
            run(tf.paragraphs[0], "Backup", 54, bold=True)
            shown.append("Backup")
            number(slide, divider, shown)
            notes(slide, DIVIDER_NOTES)
            texts[divider] = shown
        slide = prs.slides.add_slide(blank)
        shown = []
        items = parse_body(s, V, by_title)
        message = fill(s.message, V, by_title)
        if s.num == 1:
            _, tf = box(slide, 0.9, 1.7, 11.5, 1.8)
            run(tf.paragraphs[0], s.title, 40, bold=True)
            shown.append(s.title)
            _, tf = box(slide, 0.9, 3.4, 11.5, 0.7)
            run(tf.paragraphs[0], message, 22, color=BLUE)
            shown.append(message)
            add_bullets(slide, [i[1] for i in items if i[0] == "bullet"], 0.9, 4.3, 11.5, 1.8, shown)
            _, tf = box(slide, 0.9, 6.6, 9.5, 0.5)
            run(tf.paragraphs[0], status, 14, color=MUTED)
            shown.append(status)
            number(slide, 1, shown)
        else:
            frame(slide, s, message, shown)
            kinds = {i[0] for i in items}
            right = "figure" in kinds or "q" in kinds
            lx, lw = 0.6, (5.9 if right else 12.1)
            rx, rw = 6.9, 5.9
            y, avail = 1.95, 6.8
            bullets = [i[1] for i in items if i[0] == "bullet"]
            bullets_done = False
            for it in items:
                k = it[0]
                if k == "bullet":
                    if bullets_done:
                        continue
                    bullets_done = True
                    y = add_bullets(slide, bullets, lx, y, lw, avail - y, shown) + 0.1
                elif k == "table":
                    header, rows = vals.table_rows(it[1], V)
                    y = add_table(slide, header, rows, lx, y, lw, shown, avail - y - 0.2) + 0.2
                elif k == "equation":
                    p, t = figures.equation(it[1], figdir)
                    figtexts.append(("equation " + it[1], t))
                    eq_slides.setdefault(it[1], []).append(s.num)
                    y = add_picture(slide, p, lx, y, lw, 0.9) + 0.2
                elif k == "figure":
                    p, t = figures.FIGURES[it[1]](root, figdir)
                    figtexts.append(("figure " + it[1], t))
                    add_picture(slide, p, rx, 1.95, rw, 4.6)
            qs = [i for i in items if i[0] == "q"]
            if qs:
                rows = [[q[1], str(q[2])] for q in qs]
                add_table(slide, ["Likely question", "Slide"], rows, rx, 1.95, rw, shown, 4.8)
        notes(slide, [fill(p, V, by_title) for p in s.notes])
        texts[s.num] = shown
    prs.save(out_path)
    return texts, figtexts, eq_slides


# ---------------------------------------------------------------- the other outputs


def make_transcript(slides, divider, V):
    by_title = {s.title: s.num for s in slides}
    out = [
        "# Transcript",
        "",
        "This file is generated from the presenter notes of the deck. Do not edit it.",
        "",
    ]
    first_backup = True
    for s in slides:
        if s.backup and first_backup:
            out += [f"## Slide {divider}: Backup", "", *[p + "\n" for p in DIVIDER_NOTES]]
            first_backup = False
        out += [f"## Slide {s.num}: {s.title}", ""]
        out += [f"*{s.span}*" if s.span else "*Backup*", ""]
        for p in s.notes:
            out += [fill(p, V, by_title), ""]
    return "\n".join(out).rstrip() + "\n"


def status_note(V, report, present):
    pend = sorted((k, recs) for k, (recs, st) in report.items() if st == "PENDING")
    missing = [k for k, ok in present.items() if not ok]
    lines = [
        "# Build status",
        "",
        f"Records present: {sum(present.values())} of {len(present)}.",
        f"Values calculated: {len(V) - len(pend)} of {len(V)}.",
        f"Values PENDING: {len(pend)}.",
        "",
    ]
    if missing:
        lines += [
            "Records that do not exist yet: " + ", ".join(RECORD_WORDS[k] for k in missing) + ".",
            "",
        ]
    if pend:
        lines += ["| Value | Waits for |", "|---|---|"]
        for k, recs in pend:
            lines.append(f"| {k} | " + ", ".join(RECORD_WORDS[r] for r in recs) + " |")
        lines += [
            "",
            "A value is PENDING when its record does not exist, or when the record does not "
            "hold the field the value needs.",
        ]
    return "\n".join(lines) + "\n"


def equations_md(eq_slides):
    lines = ["# Equations", "", "| Equation | LaTeX source | Slides |", "|---|---|---|"]
    for name, tex in figures.EQUATIONS.items():
        nums = sorted(set(eq_slides.get(name, [])))
        lines.append(f"| {name} | `{tex}` | " + (", ".join(map(str, nums)) if nums else "none") + " |")
    lines += ["", "The study guide adds these relations, each in the entry named:", ""]
    for title, tex in guide.equation_slides():
        lines.append(f"- {title}: `{tex}`")
    return "\n".join(lines) + "\n"


def parse_podcast(text):
    """-> list of (speaker, line). Source lines start with `H:` or `P:`."""
    out = []
    for line in text.splitlines():
        m = re.match(r"^(H|P):\s*(.+)$", line)
        if m:
            out.append(("HOST" if m.group(1) == "H" else "PRESENTER", m.group(2).strip()))
    return out


def make_podcast(V, report, by_title, podcast_path):
    turns = parse_podcast(Path(podcast_path).read_text())
    lines = [
        "# Podcast script",
        "",
        "This file is generated from the podcast source. Do not edit it.",
        "",
        "Two voices: the HOST asks, the PRESENTER answers. About 9 minutes.",
        "",
    ]
    used, claims, answers = [], [], []
    cur = None
    for sp, t in turns:
        t_filled = fill(t, V, by_title)
        lines += [f"**{sp}:** {t_filled}", ""]
        names = []
        for m in PLACEHOLDER.finditer(t):
            tok = m.group(1)
            if tok.startswith("slide:"):
                continue
            name, _, spec = tok.partition(":")
            names.append(name)
            if spec == "say":
                used.append((format(V[name], "say"), format(V[name], "raw")))
        if sp == "PRESENTER":
            claims.append((t_filled, sorted({r for n in names for r in report[n][0]})))
        if sp == "HOST":
            cur = []
            answers.append(cur)
        elif cur is not None:
            cur.append(t_filled)
    lines += ["## Sources", "", "| Claim | Record |", "|---|---|"]
    for text, recs in claims:
        lines.append(
            f"| {text.replace('|', '/')} | "
            + (", ".join(RECORD_WORDS[r] for r in recs) or "the outline of the talk")
            + " |"
        )
    lines += ["", "## Rounding", "", "| Spoken number | Exact value |", "|---|---|"]
    seen = set()
    for say, raw in used:
        if (say, raw) not in seen:
            seen.add((say, raw))
            lines.append(f"| {say} | {raw} |")
    return "\n".join(lines) + "\n", [t for _, t in turns], answers


# ---------------------------------------------------------------- the whole build


def build_all(root=ROOT, out=BUILD, outline=OUTLINE, podcast=PODCAST):
    root, out = Path(root), Path(out)
    slides, divider = parse_outline(Path(outline).read_text())
    problems = [f"typed digit: {b}" for b in hand_digits(slides)]
    V, report = vals.build_values(root)
    by_title = {s.title: s.num for s in slides}
    present = vals.records_present(root)
    n_pend = sum(1 for _, st in report.values() if st == "PENDING")
    status = (
        f"Records present: {sum(present.values())} of {len(present)}. Values calculated: "
        f"{len(V) - n_pend} of {len(V)}. PENDING: {n_pend}."
    )
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    deck_path = out / "deck.pptx"
    texts, figtexts, eq_slides = make_deck(slides, divider, V, status, root, figdir, deck_path)
    transcript = make_transcript(slides, divider, V)
    podcast_md, podcast_lines, answers = make_podcast(V, report, by_title, podcast)
    guide_html = guide.make_guide(V, report, slides, divider, by_title, RECORD_WORDS, fill)

    for num, shown in texts.items():
        for t in shown:
            for what, m in checks.name_problems(t):
                problems.append(f"slide {num}: {what} '{m}'")
    for s in slides:
        for p in s.notes:
            for q in checks.ste_problems(fill(p, V, by_title)):
                problems.append(f"slide {s.num} notes: {q}")
    for p in DIVIDER_NOTES:
        problems += [f"divider notes: {q}" for q in checks.ste_problems(p)]
    for where, ts in figtexts:
        strict = not where.startswith("equation")
        for t in ts:
            for what, m in checks.name_problems(t, strict=strict):
                problems.append(f"{where}: {what} '{m}'")
    for name, text in (("transcript", transcript), ("podcast", podcast_md)):
        for what, m in checks.name_problems(text):
            problems.append(f"{name}: {what} '{m}'")
    for line in podcast_lines:
        t = fill(line, V, by_title)
        if len(t) > 300:
            problems.append(f"podcast line over 300 characters: {t[:60]}")
        problems += [f"podcast: {q}" for q in checks.ste_problems(t)]
    for k, ans in enumerate(answers):
        if not any(re.search(r"\d|PENDING", t) for t in ans):
            problems.append(f"podcast answer {k + 1} states no number")
    body = re.sub(r"<(script|style)\b.*?</\1>", "", guide_html, flags=re.S)
    for what, m in checks.name_problems(body, strict=False):
        problems.append(f"study guide: {what} '{m}'")
    if problems:
        raise BuildError("\n".join(problems))

    (out / "transcript.md").write_text(transcript)
    (out / "podcast.md").write_text(podcast_md)
    (out / "study_guide.html").write_text(guide_html)
    (out / "equations.md").write_text(equations_md(eq_slides))
    (out / "status.md").write_text(status_note(V, report, present))
    return {
        "slides": slides,
        "divider": divider,
        "values": V,
        "report": report,
        "texts": texts,
        "deck": deck_path,
        "podcast_lines": podcast_lines,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=str(BUILD))
    args = ap.parse_args(argv)
    try:
        r = build_all(args.root, args.out)
    except BuildError as e:
        print("BUILD FAILED\n" + str(e))
        return 1
    n = sum(1 for _, st in r["report"].values() if st == "PENDING")
    print(f"built {len(r['slides']) + 1} slides; {len(r['values'])} values, {n} PENDING")
    return 0


if __name__ == "__main__":
    sys.exit(main())
