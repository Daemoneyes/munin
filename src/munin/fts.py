"""SQLite FTS5 query sanitizer, search_text normalizer, and query relaxation."""

from __future__ import annotations

import re

# Matches Unicode word tokens (letters/digits, excluding underscore so snake_case splits cleanly
# during normalization while unicode61 tokenization is preserved for raw FTS sanitization).
_UNICODE61_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_IDENT_RUN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_BOUNDARY_RE = re.compile(
    r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])"
)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "many",
        "me",
        "much",
        "my",
        "not",
        "of",
        "on",
        "or",
        "our",
        "over",
        "she",
        "should",
        "so",
        "some",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def _quote_fts_token(token: str) -> str:
    escaped = token.replace('"', '""')
    return f'"{escaped}"'


def sanitize_fts_query(raw_query: str) -> str:
    """Convert any raw user query into a safe FTS5 MATCH expression with zero OperationalError.

    Every unicode61 word token is individually double-quoted (neutralizing FTS5 operators
    like NEAR, AND, OR, NOT, ^, *, :, -, /, quotes, and parentheses) and combined with AND.
    """
    tokens = _UNICODE61_TOKEN_RE.findall(raw_query)
    if not tokens:
        return ""
    deduped = list(dict.fromkeys(tokens))
    return " AND ".join(_quote_fts_token(tok) for tok in deduped)


def _stem_english(word: str) -> str:
    """Lightweight deterministic English stemmer for index/query normalization."""
    w = word.lower()
    if len(w) <= 3 or not w.isascii() or not w.isalpha():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ied") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        stem = w[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if w.endswith("ed") and len(w) > 4:
        stem = w[:-2]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if w.endswith("es") and len(w) > 4 and w[-3] in ("s", "x", "z", "h"):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def _extract_cjk_ngrams(text: str) -> list[str]:
    """Emit CJK runs and character bigrams so Chinese phrases match reliably in unicode61."""
    out: list[str] = []
    for run in _CJK_RUN_RE.findall(text):
        out.append(run)
        if len(run) >= 2:
            for idx in range(len(run) - 1):
                out.append(run[idx : idx + 2])
    return out


def normalize_search_text(text: str) -> str:
    """Produce normalized search_text with whole tokens, code subwords, EN stems, and CJK bigrams."""
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip().lower()
        if t and t not in seen:
            seen.add(t)
            tokens.append(t)

    # 1. Preserve unicode61 word tokens + stems
    for raw_tok in _UNICODE61_TOKEN_RE.findall(text):
        _add(raw_tok)
        _add(_stem_english(raw_tok))

    # 2. Split code identifiers (camelCase, PascalCase, snake_case, digits) while keeping whole token
    for ident in _IDENT_RUN_RE.findall(text):
        _add(ident)
        for part in ident.split("_"):
            if not part:
                continue
            _add(part)
            for sub in _CAMEL_BOUNDARY_RE.split(part):
                if sub:
                    _add(sub)
                    _add(_stem_english(sub))

    # 3. CJK character bigrams
    for gram in _extract_cjk_ngrams(text):
        _add(gram)

    return " ".join(tokens)


def build_relaxed_fts_queries(raw_query: str) -> list[tuple[str, float]]:
    """Build staged FTS5 queries from strictest AND to controlled OR relaxation.

    Returns list of (fts_match_expr, stage_weight).
    """
    stages: list[tuple[str, float]] = []
    seen_exprs: set[str] = set()

    def _push(expr: str, weight: float) -> None:
        if expr and expr not in seen_exprs:
            seen_exprs.add(expr)
            stages.append((expr, weight))

    # Stage 1: Exact unicode61 AND query
    strict_raw = sanitize_fts_query(raw_query)
    _push(strict_raw, 1.0)

    # Stage 2: Normalized tokens (content words only) AND query
    norm_tokens = [
        tok for tok in normalize_search_text(raw_query).split() if tok not in _EN_STOPWORDS
    ]
    if norm_tokens:
        # Use original-query primary tokens + CJK bigrams for strict normalized AND
        primary = [
            _stem_english(t)
            for t in _UNICODE61_TOKEN_RE.findall(raw_query)
            if t.lower() not in _EN_STOPWORDS
        ]
        primary_unique = list(dict.fromkeys(p for p in primary if p))
        if primary_unique:
            _push(" AND ".join(_quote_fts_token(t) for t in primary_unique), 0.9)

        # Stage 3: Controlled OR relaxation over informative tokens (drop 1-char ASCII like 'h'/'m' from 'H&M')
        or_tokens = list(
            dict.fromkeys(t for t in norm_tokens if not (t.isascii() and len(t) < 2))
        )
        if len(or_tokens) > 1:
            _push(" OR ".join(_quote_fts_token(t) for t in or_tokens), 0.65)

    return stages
