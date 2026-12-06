"""Locks on the documentation and the example gallery.

Five invariants, each a test below:

1. ``test_markdown_links_resolve``: every relative ``[text](target)`` link (and
   ``[label]: target`` reference) in every ``*.md`` file of the repository points
   to a file or directory that exists.
2. ``test_no_deprecated_5x_names``: the documentation, ``examples/`` and
   ``theory/`` make no use of a 5.x name.  The list of 5.x names is not written
   here: it is read from the deprecation shims (``resona._legacy``) and the
   migration map (``resona._legacy._functor.F``), so a new shim extends the check.
   Exempt: ``CHANGELOG.md``, release notes, and the ``## Migrating from 5.x``
   section of ``README.md``.
3. ``test_prose_rules``: in the prose of the documentation (fenced code removed)
   at most one em dash per 120 words; no banned stock phrase, emoji, circled
   digit, internal code word, version archaeology or shouted word.  The same
   token rules, and the em-dash cap, apply to the comments and strings of the
   scripts in ``examples/`` and ``theory/``.
4. ``test_markdown_python_snippets_run``: every ```` ```python ```` block in
   ``README.md``, ``COOKBOOK.md`` and ``docs/**/*.md`` runs.  The blocks of one
   page run in order in one namespace (later blocks may use names defined by
   earlier ones), in one subprocess per page, under
   ``-W error::DeprecationWarning``.

   A block that is illustrative only (it needs a GPU, data the reader supplies,
   or runs for minutes) is marked in one of two ways and is then not executed:

   * an HTML comment ``<!-- no-run -->`` on the last non-blank line before the
     opening fence, or
   * the info string ``python no-run`` on the fence itself.

   The marker is visible in the source, so a reader of the raw file knows the
   block is not executed.
5. ``test_flagship_examples_run_clean``: ``examples/showcase.py`` and the three
   focused 6.0 examples run with exit code 0 and no ``DeprecationWarning``.

Opt-in sweep: with ``RESONA_RUN_ALL_SCRIPTS=1`` every script in ``theory/`` and
``examples/`` runs under ``-W error::DeprecationWarning`` and must exit 0
(``test_every_script_runs_clean``).  The sweep takes tens of minutes on a laptop.

The subprocess tests (4, 5 and the sweep) carry the ``slow_docs`` marker;
``pytest -m "not slow_docs"`` keeps only the fast static checks (the wheel
builds do this).

Timeouts (seconds) can be raised with ``RESONA_SNIPPET_TIMEOUT`` and
``RESONA_SCRIPT_TIMEOUT``.  A subprocess that fails only because an optional
third-party package (torch, cupy, matplotlib, scipy, ...) is missing is skipped,
not failed.
"""
from __future__ import annotations

import ast
import io
import json
import os
import codecs
import re
import subprocess
import sys
import tempfile
import textwrap
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:          # this checkout, not another installed copy
    sys.path.insert(0, str(ROOT))

def _lex(word):
    """Banned-lexicon entries are stored ROT13-encoded so this file does not trip its own scan."""
    return codecs.decode(word, "rot13")


_SKIP_DIRS = {".git", "specs", "build", "dist", ".pytest_cache", ".venv", "node_modules", "__pycache__",
              ".audit"}

SHOWCASE_SCRIPTS = [
    "examples/showcase.py",
    "examples/nonsmooth_ravine_eremin.py",
    "examples/certified_polar_and_roots.py",
    "examples/precision_matrix_cleaning.py",
]

NO_RUN_COMMENT = "<!-- no-run -->"
NO_RUN_INFO = "no-run"


# --------------------------------------------------------------------------- file sets
def _walk(pattern: str):
    out = []
    for p in sorted(ROOT.rglob(pattern)):
        rel = p.relative_to(ROOT)
        if any(part in _SKIP_DIRS or part.endswith(".egg-info") or (part.startswith(".") and part != ".github")
               for part in rel.parts[:-1]):
            continue
        out.append(p)
    return out


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def all_markdown():
    return _walk("*.md")


def _is_history(rel: str) -> bool:
    """Release history may quote old names and old versions."""
    name = rel.rsplit("/", 1)[-1].lower()
    return name == "changelog.md" or name.startswith("release_notes") or name.startswith("release-notes")


def prose_markdown():
    """The human documentation the prose rules apply to."""
    out = []
    for p in all_markdown():
        rel = _rel(p)
        top = "/" not in rel
        if rel == "RELEASE_NOTES_6.0.0.md" or (top and not _is_history(rel)) \
                or (rel.startswith("docs/") and not _is_history(rel)) \
                or (rel.startswith("examples/") and p.name == "README.md"):
            out.append(p)
    return out


def doc_markdown_for_names():
    """Markdown searched for 5.x names: everything except release history."""
    return [p for p in all_markdown() if not _is_history(_rel(p))]


def snippet_markdown():
    out = [ROOT / "README.md", ROOT / "COOKBOOK.md"]
    out += [p for p in _walk("*.md") if _rel(p).startswith("docs/")]
    return [p for p in out if p.exists()]


def all_scripts():
    return [p for p in _walk("*.py") if _rel(p).split("/")[0] in ("examples", "theory")]


# --------------------------------------------------------------------------- markdown parsing
_FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")


def split_markdown(text: str):
    """Yield ``(kind, start_line, lines, info, marker_before)``; kind is 'prose' or 'code'."""
    lines = text.splitlines()
    blocks, buf, start, i = [], [], 1, 0
    while i < len(lines):
        m = _FENCE.match(lines[i])
        if m:
            if buf:
                blocks.append(("prose", start, buf, "", False))
            prev = next((ln.strip() for ln in reversed(lines[:i]) if ln.strip()), "")
            fence, info = m.group(2), m.group(3).strip()
            code, j = [], i + 1
            while j < len(lines):
                mm = _FENCE.match(lines[j])
                if mm and mm.group(2)[0] == fence[0] and len(mm.group(2)) >= len(fence) and not mm.group(3).strip():
                    break
                code.append(lines[j])
                j += 1
            blocks.append(("code", i + 2, code, info, prev == NO_RUN_COMMENT))
            buf, start, i = [], j + 2, j + 1
            continue
        buf.append(lines[i])
        i += 1
    if buf:
        blocks.append(("prose", start, buf, "", False))
    return blocks


def _without_inline_code(line: str) -> str:
    return re.sub(r"`+[^`]*`+", " ", line)


def prose_lines(text: str, drop_inline_code=True):
    """``(line_no, line)`` of prose: fenced code, HTML comments and table rules removed."""
    out = []
    in_comment = False
    for kind, start, lines, _, _ in split_markdown(text):
        if kind != "prose":
            continue
        for k, ln in enumerate(lines):
            s = ln
            if in_comment:
                if "-->" in s:
                    s, in_comment = s.split("-->", 1)[1], False
                else:
                    continue
            s = re.sub(r"<!--.*?-->", " ", s)
            if "<!--" in s:
                s, in_comment = s.split("<!--", 1)[0], True
            if re.fullmatch(r"\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*", s):
                continue
            if drop_inline_code:
                s = _without_inline_code(s)
            out.append((start + k, s))
    return out


# --------------------------------------------------------------------------- 1. links
_LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_REFDEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s+.*)?$")


def _external(target: str) -> bool:
    return bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target)) or target.startswith("#") or target.startswith("//")


def _broken_links(md: Path):
    bad = []
    text = md.read_text(encoding="utf-8")
    for ln, line in prose_lines(text, drop_inline_code=False):
        line = _without_inline_code(line)
        targets = [m.group(1) for m in _LINK.finditer(line)]
        m = _REFDEF.match(line)
        if m:
            targets.append(m.group(1))
        for t in targets:
            if _external(t):
                continue
            path = t.split("#", 1)[0].split("?", 1)[0]
            if not path:
                continue
            from urllib.parse import unquote
            path = unquote(path)
            dest = (ROOT / path.lstrip("/")) if path.startswith("/") else (md.parent / path)
            if not dest.exists():
                bad.append(f"{_rel(md)}:{ln}: broken link -> {t}")
    return bad


def test_markdown_links_resolve():
    files = all_markdown()
    assert files, "no markdown found"
    bad = [b for md in files for b in _broken_links(md)]
    assert not bad, "broken relative links:\n" + "\n".join(bad)


# --------------------------------------------------------------------------- 2. 5.x names
def legacy_names():
    """Qualified 5.x names, derived from the shim tables and the migration map.

    Returns ``(qualified, bare)``: ``qualified`` holds dotted paths such as
    ``resona.lift``, ``resona.free.rie_clean``, ``resona.of``; ``bare`` holds the
    distinctive leaf names (with an underscore, absent from the 6.0 namespace)
    that are searched for on their own in markdown, as a call ``mp_spikes(`` or
    as inline code ``mp_spikes``; a label such as ``sigma_min=`` is not a use.
    """
    import resona
    from resona import _legacy
    from resona._legacy import _functor

    subsystems = ("operator", "free", "rmt", "algebra", "dynamics", "defect", "solve")
    new_names = set(resona.__all__)
    for s in subsystems:
        new_names |= set(getattr(resona, s).__all__)

    qualified = {f"resona.{m}" for m in _legacy.OLD_MODULES}
    qualified |= {f"resona.{n}" for n in _legacy.TOP_LEVEL}
    for pkg, (table, _) in _legacy.SUBPACKAGE_LEGACY.items():
        qualified |= {f"resona.{pkg}.{n}" for n in table}
    leaves = {m for m in _legacy.OLD_MODULES}          # cloud_flow, wkernel, ...
    for old, (new, _row, _tag) in _functor.F.items():
        mod, _, rest = old.partition(".")
        if mod.startswith("_"):
            qualified.add(f"resona.{mod}")          # private 5.x module paths (resona._krylov)
            continue
        if mod in subsystems:
            if old == new or mod not in _legacy.SUBPACKAGE_LEGACY:   # same name in 6.0: not deprecated
                continue
            qualified.add(f"resona.{old}")
        else:
            qualified.add(f"resona.{mod}")
            if rest.startswith("Spectral."):
                qualified.add(f"resona.{rest}")       # resona.Spectral.of ...
                continue                              # methods: caught when the snippet runs
        if "." not in rest and rest != new.rsplit(".", 1)[-1]:
            leaves.add(rest)                          # functions renamed in 6.0
    for pkg, (table, _) in _legacy.SUBPACKAGE_LEGACY.items():
        leaves |= set(table)
    bare = {n for n in leaves if "_" in n.strip("_") and n not in new_names and not n.startswith("_")}
    return qualified, bare


def _deprecated_hit(dotted: str, qualified):
    parts = dotted.split(".")
    for k in range(len(parts), 1, -1):
        cand = ".".join(parts[:k])
        if cand in qualified:
            return cand
    return None


class _PyLegacyFinder(ast.NodeVisitor):
    """Resolve names bound to resona modules and report every deprecated path used."""

    def __init__(self, qualified, aliases=None):
        self.q = qualified
        self.aliases = dict(aliases or {})
        self.hits = []

    def _hit(self, node, dotted):
        h = _deprecated_hit(dotted, self.q)
        if h:
            self.hits.append((getattr(node, "lineno", 0), dotted, h))

    def visit_Import(self, node):
        for a in node.names:
            if a.name == "resona" or a.name.startswith("resona."):
                self._hit(node, a.name)
                if a.asname:
                    self.aliases[a.asname] = a.name
                else:
                    self.aliases["resona"] = "resona"

    def visit_ImportFrom(self, node):
        mod = node.module or ""
        if node.level == 0 and (mod == "resona" or mod.startswith("resona.")):
            self._hit(node, mod)
            for a in node.names:
                full = f"{mod}.{a.name}"
                self._hit(node, full)
                self.aliases[a.asname or a.name] = full

    def visit_Attribute(self, node):
        chain, base = [], node
        while isinstance(base, ast.Attribute):
            chain.append(base.attr)
            base = base.value
        if isinstance(base, ast.Name) and base.id in self.aliases:
            dotted = ".".join([self.aliases[base.id]] + chain[::-1])
            self._hit(node, dotted)
            return
        self.generic_visit(node)

    def visit_Name(self, node):
        if node.id in self.aliases and isinstance(node.ctx, ast.Load):
            self._hit(node, self.aliases[node.id])


def _dedupe(hits):
    seen, out = set(), []
    for h in hits:
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out


def legacy_hits_in_python(src: str, qualified, aliases=None):
    tree = ast.parse(src)
    f = _PyLegacyFinder(qualified, aliases)
    f.visit(tree)
    # an import that binds a deprecated module is reported once, at the import
    return _dedupe([(ln, h) for ln, _d, h in f.hits]), f.aliases


def _markdown_name_patterns(qualified, bare):
    pats = []
    tails = sorted({q[len("resona."):] for q in qualified}, key=len, reverse=True)
    alt = "|".join(re.escape(t) for t in tails)
    pats.append(re.compile(rf"(?<![\w.])(?:resona|rs)\.(?:{alt})(?![\w])"))
    sub = sorted({q.split(".", 2)[1] + "." + q.split(".", 2)[2] for q in qualified
                  if q.count(".") == 2 and q.split(".")[1] in ("free", "defect", "solve")}, key=len, reverse=True)
    if sub:
        pats.append(re.compile(r"(?<![\w.])(?:" + "|".join(re.escape(s) for s in sub) + r")(?![\w])"))
    pats.append(re.compile(r"(?<![\w.])Spectral\.of(?![\w])"))
    mods = sorted({q.split(".")[1] for q in qualified if q.count(".") == 1}, key=len, reverse=True)
    malt = "|".join(re.escape(m) for m in mods)
    pats.append(re.compile(rf"\bfrom\s+resona\s+import\s+[^\n#]*\b(?:{malt})\b"))
    pats.append(re.compile(rf"\b(?:from|import)\s+resona\.(?:{malt})\b"))
    if bare:
        balt = "|".join(re.escape(b) for b in sorted(bare, key=len, reverse=True))
        pats.append(re.compile(rf"(?<![\w.])(?:{balt})(?=\s*\()"))          # a call: mp_spikes(
        pats.append(re.compile(rf"`(?:{balt})(?:\(\))?`"))                  # a name in prose: `mp_spikes`
    pats.append(re.compile(r"\bv4_showcase\b"))           # the 4.x flagship, now examples/showcase.py
    return pats


def _migration_section(rel: str, lines):
    """Line numbers (1-based) of README's 'Migrating from 5.x' section."""
    if rel != "README.md":
        return set()
    out, inside = set(), False
    for k, ln in enumerate(lines, 1):
        if re.match(r"^#{1,6}\s", ln):
            inside = bool(re.match(r"^#{1,6}\s+Migrating from 5", ln))
        if inside:
            out.add(k)
    return out


def legacy_violations():
    qualified, bare = legacy_names()
    pats = _markdown_name_patterns(qualified, bare)
    bad = []
    for md in doc_markdown_for_names():
        rel = _rel(md)
        text = md.read_text(encoding="utf-8")
        lines = text.splitlines()
        exempt = _migration_section(rel, lines)
        for k, ln in enumerate(lines, 1):
            if k in exempt:
                continue
            for p in pats:
                for m in p.finditer(ln):
                    bad.append(f"{rel}:{k}: {m.group(0).strip()}")
    for py in all_scripts():
        rel = _rel(py)
        src = py.read_text(encoding="utf-8")
        try:
            hits, _ = legacy_hits_in_python(src, qualified)
        except SyntaxError as e:
            bad.append(f"{rel}: does not parse: {e}")
            continue
        bad += [f"{rel}:{ln}: {h}" for ln, h in hits]
        for k, ln in enumerate(src.splitlines(), 1):
            if re.search(r"\bv4_showcase\b", ln):
                bad.append(f"{rel}:{k}: v4_showcase")
    return _dedupe(bad)


def test_legacy_name_table_is_derived():
    qualified, bare = legacy_names()
    for q in ("resona.lift", "resona.cost", "resona.of", "resona.Spectral", "resona.free.rie_clean",
              "resona.solve.catastrophe_solve", "resona.defect.sigma_min", "resona.free.order_matrix"):
        assert q in qualified, q
    for b in ("mp_spikes", "mp_shrink", "rie_clean", "catastrophe_solve", "order_matrix", "sigma_min"):
        assert b in bare, b
    for keep in ("resona.free", "resona.defect", "resona.solve", "resona.solve.rayleigh_polish",
                 "resona.defect.hard_points", "resona.free.freeness_defect"):
        assert keep not in qualified, keep
    src = "import resona as rs\nfrom resona import free\nx = rs.of(A)\ny = free.rie_clean(e, 0.5)\nz = rs.probe(A)\n"
    hits, _ = legacy_hits_in_python(src, qualified)
    assert [h for _, h in hits] == ["resona.of", "resona.free.rie_clean"]


def test_scripts_parse():
    bad = []
    for py in all_scripts():
        try:
            ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        except SyntaxError as e:
            bad.append(f"{_rel(py)}: {e}")
    assert not bad, "\n".join(bad)


def test_no_deprecated_5x_names():
    bad = legacy_violations()
    assert not bad, f"{len(bad)} uses of 5.x names:\n" + "\n".join(bad)


# --------------------------------------------------------------------------- 3. prose rules
EM_DASH = "—"
WORDS_PER_EM_DASH = 120

BANNED_PHRASES = [
    "already-solved information", "field of already-solved", "extraction, not creation",
    "Solving is extraction", "not a metaphor", "literally Heisenberg", "Strike a bell",
    "Notes that save you a day", "First time here", "enter through your door", "Professors' Wall",
    "Professors’ Wall", "built, verified, interrogated", "operator's complete sound",
    "one locus, five names", "sharp synthesis", "New in 4.0", "4.0 addendum",
]
BANNED_PATTERNS = [
    (re.compile(r"[\U0001F000-\U0001FAFF]"), "emoji"),
    (re.compile(r"[☀-⛿✀-➿⭐⭕️]"), "emoji / dingbat"),
    (re.compile(r"[①-⓿㉑-㉟㊱-㊿]"), "circled digit"),
    (re.compile(r"\bNew in \d+(\.\d+)*\b"), "version archaeology"),
    (re.compile(r"\b\d+\.\d+ addendum\b", re.I), "version archaeology"),
    (re.compile(r"\(\d+\.\d+\+\)"), "version archaeology"),
    (re.compile(r"\((?:[1-5])\.\d\)"), "version archaeology"),
    (re.compile(r"\b" + _lex("FCRP") + r"_\w*"), "internal code word"),
    (re.compile(r"\b" + _lex("FBY") + r"-\d+"), "internal code word"),
    (re.compile(r"\bN(?:2[1-9]|[3-5]\d|6[0-5])\b"), "internal code word"),
    (re.compile(r"\bPass [123]\b"), "internal code word"),
    (re.compile(r"\b(?:" + "|".join(_lex(w) for w in ['Theivpu', 'Xhyntvan', 'Ibvfuivyyb', 'Chmvxbin', 'Fuhoavxbi', 'Ncregher', 'xvoreargvxn']) + r")\b", re.I),
     "internal code word"),
    (re.compile(r"\b(?:" + "|".join(_lex(w) for w in ['Pynhqr', 'Naguebcvp', 'PungTCG']) + r"|GPT-\d\w*)\b"), "AI mention"),
    (re.compile(r"\bAI\b"), "AI mention"),
]

# Upper-case tokens that are names or acronyms, not emphasis.
ACRONYMS = set("""
API APIS BBP BCH BLAS CDF CFL CG CI CPU CPUS CUDA CSR DMD DOS ECG EEG FFT FP GMRES GOE GSE GUE GPU GPUS
HTML JAX JIT KPM KPZ LAPACK LDOS LIGO LLM LOBPCG LSQR MINRES MKL MLE MP MPS NASA NIST NMR NVIDIA ODE ODES
OOS PCA PDE PDES PDF PNG QR RIE RMT RMS RNG SLQ SPD SVD SVG SYK TFIM TW USB UTF XLA YAML JSON NOT AND OR
OPENBLAS CSV FDA GNSS MNIST CIFAR LDA ICA QCD QED IPR WKB DFT KAM BEC MOSFET BLAS DNA RNA NNZ RAM ARPACK
SCIPY PSD MSE RMSE KL PSF FIR IIR IID OLS GARCH ARMA VAR CAPM ETF HFT SPX PNL PDF ELBO SGD ADAM NTK
LSTM CNN RNN MLP ROM POD SINDY EDMD KKT LP QP SDP BFGS LBFGS ADMM CGS CPLX MIMO SNR SVT ACF GFLOP GFLOPS
NUMA TPU TPUS FLOP FLOPS ODE IVP BVP FEM FDM FVM CAD MRI CT EKG LTI SISO RLC AC DC FM AM NN DOI ISBN
JWST SIAM MOND ABAB AABB ABBA IEEE IFIP USSR MIT BSD GPL README LICENSE CHANGELOG TODO FIXME UTC ISO OK NAN INF LOG EXP ID IDS PASS FAIL TRUE FALSE NONE
""".split())


def _shouted(line: str):
    s = re.sub(r"\$[^$]*\$", " ", line)                   # math
    s = re.sub(r"\]\([^)]*\)", "]", s)                    # link targets
    s = re.sub(r"https?://\S+", " ", s)
    out = []
    for m in re.finditer(r"(?<![\w./-])[A-Z][A-Z]+(?:-[A-Z]+)*(?![\w/-])(?!\.\w)", s):
        tok = m.group(0)
        parts = tok.split("-")
        if any(len(p) < 3 for p in parts) and len(parts) == 1:
            continue
        if all(p in ACRONYMS or len(p) < 3 for p in parts):
            continue
        if len(parts) == 1 and len(tok) < 4:
            continue
        out.append(tok)
    return out


def _token_violations(rel: str, numbered_lines, check_caps=True):
    bad = []
    for ln, line in numbered_lines:
        for ph in BANNED_PHRASES:
            if ph.lower() in line.lower():
                bad.append(f"{rel}:{ln}: banned phrase {ph!r}")
        for pat, what in BANNED_PATTERNS:
            for m in pat.finditer(line):
                bad.append(f"{rel}:{ln}: {what} {m.group(0)!r}")
        if check_caps:
            for tok in _shouted(line):
                bad.append(f"{rel}:{ln}: shouted word {tok!r}")
    return bad


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z][A-Za-z'’-]*", text))


def _em_dash_violation(rel: str, text: str):
    n_dash, n_words = text.count(EM_DASH), _word_count(text)
    if n_dash and n_dash * WORDS_PER_EM_DASH > n_words:
        return [f"{rel}: {n_dash} em dashes in {n_words} words of prose "
                f"(cap: 1 per {WORDS_PER_EM_DASH} words, i.e. {n_words // WORDS_PER_EM_DASH})"]
    return []


def python_prose(src: str):
    """``(line_no, text)`` of the comments and string literals of a script."""
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in (tokenize.COMMENT, tokenize.STRING):
                for k, ln in enumerate(tok.string.splitlines()):
                    out.append((tok.start[0] + k, ln))
            elif sys.version_info >= (3, 12) and tok.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
                out.append((tok.start[0], tok.string))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = list(enumerate(src.splitlines(), 1))
    return out


def prose_violations():
    bad = []
    for md in prose_markdown():
        rel = _rel(md)
        text = md.read_text(encoding="utf-8")
        pl = prose_lines(text)
        bad += _em_dash_violation(rel, "\n".join(s for _, s in pl))
        bad += _token_violations(rel, pl)
        # emoji, circled digits and code words are banned inside code blocks too
        code = [(start + k, ln) for kind, start, lines, _, _ in split_markdown(text) if kind == "code"
                for k, ln in enumerate(lines)]
        bad += [b for b in _token_violations(rel, code, check_caps=False)
                if "banned phrase" in b or "emoji" in b or "circled" in b or "code word" in b]
    for py in all_scripts():
        rel = _rel(py)
        pl = python_prose(py.read_text(encoding="utf-8"))
        bad += _em_dash_violation(rel, "\n".join(s for _, s in pl))
        bad += _token_violations(rel, pl, check_caps=False)
    return bad


def test_prose_rules():
    bad = prose_violations()
    assert not bad, f"{len(bad)} prose-rule violations:\n" + "\n".join(bad)


def test_prose_rule_machinery():
    md = "Intro text here.\n\n```python\nx = 1  # — — —\n```\n\nA NON-HERMITIAN operator and an SVD.\n"
    pl = prose_lines(md)
    assert EM_DASH not in "".join(s for _, s in pl)
    assert [t for _, s in pl for t in _shouted(s)] == ["NON-HERMITIAN"]
    assert _em_dash_violation("x", "word " * 119 + EM_DASH)
    assert not _em_dash_violation("x", "word " * 120 + EM_DASH)
    assert _token_violations("x", [(1, "First time here? ① New in 4.0")], check_caps=False)


# --------------------------------------------------------------------------- 4. snippets
_RUNNER = textwrap.dedent(r'''
    import json, sys, traceback, warnings
    warnings.filterwarnings("error", category=DeprecationWarning)
    try:
        import matplotlib
        matplotlib.use("Agg")
    except Exception:
        pass
    blocks = json.load(sys.stdin)
    ns = {"__name__": "__main__"}
    for name, line, code in blocks:
        try:
            exec(compile(code, f"{name}:{line}", "exec"), ns)
        except SystemExit as e:
            if e.code not in (None, 0):
                print(f"SNIPPET FAILED {name}:{line}: SystemExit({e.code})", file=sys.stderr)
                sys.exit(1)
        except BaseException:
            print(f"SNIPPET FAILED {name}:{line}", file=sys.stderr)
            traceback.print_exc()
            sys.exit(1)
    print(f"OK {len(blocks)} blocks")
''')


def _doctest_code(lines):
    if not any(ln.lstrip().startswith(">>> ") for ln in lines):
        return "\n".join(lines)
    out = []
    for ln in lines:
        s = ln.lstrip()
        if s.startswith(">>> ") or s == ">>>":
            out.append(s[4:])
        elif s.startswith("... ") or s == "...":
            out.append(s[4:])
    return "\n".join(out)


def python_blocks(md: Path):
    """Runnable python blocks of a page: ``[(rel, first_code_line, code)]`` and the skipped count."""
    blocks, skipped = [], 0
    for kind, start, lines, info, marker in split_markdown(md.read_text(encoding="utf-8")):
        if kind != "code":
            continue
        words = info.split()
        if not words or words[0].lower() not in ("python", "py", "python3"):
            continue
        if marker or NO_RUN_INFO in words[1:]:
            skipped += 1
            continue
        blocks.append((_rel(md), start, textwrap.dedent(_doctest_code(lines))))
    return blocks, skipped


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("MPLBACKEND", "Agg")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, "2")
    return env


_OPTIONAL = re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'")


def _skip_if_optional_missing(stderr: str, what: str):
    m = _OPTIONAL.search(stderr or "")
    if m and not m.group(1).startswith("resona"):
        pytest.skip(f"{what}: optional package {m.group(1)!r} is not installed")


def _run(args, timeout, stdin=None):
    with tempfile.TemporaryDirectory() as wd:
        return subprocess.run([sys.executable, "-W", "error::DeprecationWarning", *args], cwd=wd, env=_env(),
                              input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout)


def _tail(s: str, n=40):
    return "\n".join((s or "").splitlines()[-n:])


@pytest.mark.slow_docs
@pytest.mark.parametrize("md", snippet_markdown(), ids=_rel)
def test_markdown_python_snippets_run(md):
    blocks, _skipped = python_blocks(md)
    if not blocks:
        pytest.skip(f"{_rel(md)}: no runnable python blocks")
    timeout = float(os.environ.get("RESONA_SNIPPET_TIMEOUT", 900))
    try:
        r = _run(["-c", _RUNNER], timeout, stdin=json.dumps(blocks))
    except subprocess.TimeoutExpired:
        pytest.fail(f"{_rel(md)}: snippets did not finish in {timeout:.0f} s")
    if r.returncode != 0:
        _skip_if_optional_missing(r.stderr, _rel(md))
    if r.returncode != 0:
        pytest.fail(f"{_rel(md)}: a snippet failed\n{_tail(r.stderr)}", pytrace=False)
    if "DeprecationWarning" in r.stderr:
        pytest.fail(f"{_rel(md)}: DeprecationWarning\n{_tail(r.stderr)}", pytrace=False)


def test_snippet_markers():
    md = ("a\n\n<!-- no-run -->\n```python\nraise SystemExit(3)\n```\n\n```python no-run\nimport torch\n```\n\n"
          "```python\nx = 2\n```\n\n```\nplain\n```\n")
    with tempfile.TemporaryDirectory(dir=ROOT / "tests") as d:
        p = Path(d) / "t.md"
        p.write_text(md, encoding="utf-8")
        blocks, skipped = python_blocks(p)
    assert skipped == 2 and [b[2] for b in blocks] == ["x = 2"]


# --------------------------------------------------------------------------- 5. examples
def _run_script(rel: str, timeout: float):
    path = ROOT / rel
    assert path.exists(), f"{rel} is missing"
    try:
        r = _run([str(path)], timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{rel}: did not finish in {timeout:.0f} s")
    if r.returncode != 0:
        _skip_if_optional_missing(r.stderr, rel)
    if r.returncode != 0:
        pytest.fail(f"{rel}: exit code {r.returncode}\n{_tail(r.stderr)}", pytrace=False)
    if "DeprecationWarning" in r.stderr:
        pytest.fail(f"{rel}: DeprecationWarning\n{_tail(r.stderr)}", pytrace=False)


@pytest.mark.slow_docs
@pytest.mark.parametrize("rel", SHOWCASE_SCRIPTS)
def test_flagship_examples_run_clean(rel):
    _run_script(rel, float(os.environ.get("RESONA_SCRIPT_TIMEOUT", 1800)))


_ALL = os.environ.get("RESONA_RUN_ALL_SCRIPTS", "") not in ("", "0")


@pytest.mark.slow_docs
@pytest.mark.skipif(not _ALL, reason="set RESONA_RUN_ALL_SCRIPTS=1 to run every script in theory/ and examples/")
@pytest.mark.parametrize("rel", [_rel(p) for p in all_scripts()])
def test_every_script_runs_clean(rel):
    _run_script(rel, float(os.environ.get("RESONA_SCRIPT_TIMEOUT", 1800)))
