# ruff: noqa: E501
"""Build-time checks on every text the talk shows or says: no private names, paths, ids or tokens
(`name_problems`), and the Simplified Technical English limits of the writing rules
(`ste_problems`). The build fails if either returns a problem."""

import re

PERSONAL = [
    r"\bEder\b",
    r"\bSousa\b",
    r"emarinhoss",
    r"edmarinhosousa",
    r"esousa",
    r"\bbwb\b",
    r"tanker",
]
STRICT = [
    (r"[\w.+-]+@[\w-]+\.[\w.]+", "an address"),
    (r"\b(?:ghp_|github_pat_|sk-|AKIA|xox[bp]-|Bearer\s)\w*", "a token"),
    (r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,}\b", "a hash"),
    (r"(?:\b[\w.-]{2,}/)+[\w.-]{2,}", "a path"),
    (r"\b[\w-]+\.(?:py|json|h5|md|pdf|tex|pt|log|sh|yml|toml|pptx|html)\b", "a file name"),
    (r"\b(?:apno|numpy|torch|pytest|h5py|scipy|matplotlib|pptx)\b", "a module name"),
    (r"\b(?:test[_-](?:in|ext)|s5-val)[-_]\w+", "a case id"),
    (r"\b(?:sym|sub\d?)-mg\d\b", "a case id"),
    (r"\b[a-z0-9]+_[a-z0-9_]+\b", "an identifier"),
]
GUIDE_STRICT = {
    "a path",
    "a file name",
    "a module name",
    "a folder name",
    "a case id",
    "a hash",
    "a token",
    "an address",
}


def name_problems(text, strict=True):
    """List of (what, matched text). strict=False is for the study guide, which names variables by
    their code names but never a module, file, folder, case or person."""
    out = []
    for pat in PERSONAL:
        for m in re.finditer(pat, text, re.I):
            out.append(("a private name", m.group(0)))
    for pat, what in STRICT:
        if not strict and what not in GUIDE_STRICT:
            continue
        for m in re.finditer(pat, text):
            out.append((what, m.group(0)))
    return out


# ---------------------------------------------------------------- simplified technical english

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"])")
IRREGULAR = (
    "shown|given|made|done|seen|known|taken|written|drawn|run|built|held|found|chosen|set|"
    "put|lost|kept|sent|brought"
)
PASSIVE = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being)\s+(?:not\s+|also\s+|then\s+)?"
    rf"(?:\w+ed|{IRREGULAR})\b",
    re.I,
)
PASSIVE_OK = {"limited", "unlike", "related", "needed", "based", "red", "speed", "need", "indeed"}
BANNED = [
    r"\bcomput\w*",
    r"\butili[sz]e\w*",
    r"\bdisplay\w*",
    r"\bmistake\w*",
    r"\bdiverg\w*",
    r"worth noting",
    r"in a nutshell",
    r"\bbasically\b",
    r"\bessentially\b",
    r"\bkind of\b",
    r"\bsort of\b",
    r"\ba lot\b",
    r"\bvery\b",
    r"\breally\b",
    r"\bjust\b",
    r"\bfunction of\b",
    r"\bwork out\b",
    r"\btune[ds]?\b",
]
SYNONYMS = [
    ("calculate", "determine"),
    ("error", "deviation"),
    ("use", "employ"),
    ("show", "present"),
    ("train", "teach"),
]
MAX_WORDS, MAX_SENTENCES = 20, 6


def words(sentence):
    return [w for w in re.split(r"\s+", sentence.strip()) if re.search(r"[A-Za-z0-9]", w)]


def sentences(paragraph):
    return [s for s in SENTENCE_END.split(paragraph.strip()) if s.strip()]


def ste_problems(paragraph):
    """Problems in one paragraph: sentence length, sentence count, passive voice, banned words and
    a mixed use of two words for one thing."""
    out = []
    sents = sentences(paragraph)
    if len(sents) > MAX_SENTENCES:
        out.append(f"{len(sents)} sentences in a paragraph (limit {MAX_SENTENCES})")
    for s in sents:
        n = len(words(s))
        if n > MAX_WORDS:
            out.append(f"{n} words (limit {MAX_WORDS}): {s}")
        for m in PASSIVE.finditer(s):
            if m.group(0).split()[-1].lower() not in PASSIVE_OK:
                out.append(f"passive voice '{m.group(0)}': {s}")
    for pat in BANNED:
        for m in re.finditer(pat, paragraph, re.I):
            out.append(f"banned word or phrase '{m.group(0)}'")
    low = paragraph.lower()
    for a, b in SYNONYMS:
        if re.search(rf"\b{a}\w*", low) and re.search(rf"\b{b}\w*", low):
            out.append(f"both '{a}' and '{b}' for one meaning")
    return out
