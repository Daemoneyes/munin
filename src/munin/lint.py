"""Read-only OKF v0.3 vault linter for Munin (`munin lint`).

Checks:
1. Broken wikilinks (`[[target]]`, `[[target|alias]]`) and relative `.md` links.
2. Orphan concept pages not referenced by `okf/index.md` or their parent `<topic>/index.md`.
3. Frontmatter hygiene (required keys + no promoted page left in `status: "proposed"`).
4. Duplicate `claim_id` entries across pages.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)#\s]+\.md)(?:#[^)\s]*)?\)")
_CLAIM_ID_RE = re.compile(r'^\s*-\s+claim_id:\s*["\']?([^"\'\s]+)["\']?\s*$', re.MULTILINE)
_FENCE_RE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)


@dataclass(frozen=True, slots=True)
class LintIssue:
    """A single actionable OKF lint finding."""

    code: str
    page: str
    detail: str


@dataclass(frozen=True, slots=True)
class LintReport:
    """Structured result of `lint_okf_vault`."""

    okf_dir: str
    pages_scanned: int
    moc_pages: int
    concept_pages: int
    issues: tuple[LintIssue, ...]

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0

    def to_json(self) -> str:
        payload = asdict(self)
        payload["ok"] = self.ok
        payload["issue_count"] = len(self.issues)
        return json.dumps(payload, ensure_ascii=False, indent=2)


def _split_frontmatter(text: str) -> tuple[str, str]:
    if not text.startswith("---\n"):
        return "", text
    end_idx = text.find("\n---\n", 4)
    if end_idx == -1:
        return "", text
    return text[4:end_idx], text[end_idx + 5 :]


def _resolve_wikilink(target: str, *, okf_dir: Path, all_rel_stems: set[str]) -> bool:
    clean = target.strip().strip("/")
    if not clean:
        return False
    if clean.endswith(".md"):
        clean = clean[:-3]
    if clean in all_rel_stems:
        return True
    if f"{clean}/index" in all_rel_stems:
        return True
    return (okf_dir / f"{clean}.md").is_file() or (okf_dir / clean / "index.md").is_file()


def lint_okf_vault(canonical_repo_root: Path) -> LintReport:
    """Run read-only OKF v0.3 structural & link hygiene checks on `<canonical_repo>/okf/`."""
    okf_dir = (canonical_repo_root.resolve() / "okf").resolve()
    if not okf_dir.is_dir():
        return LintReport(
            okf_dir=str(okf_dir),
            pages_scanned=0,
            moc_pages=0,
            concept_pages=0,
            issues=(LintIssue(code="missing_okf_dir", page="okf/", detail="okf/ directory not found"),),
        )

    md_files = sorted(p for p in okf_dir.rglob("*.md") if not p.is_symlink())
    rel_paths = {p: p.relative_to(okf_dir).as_posix() for p in md_files}
    all_rel_stems = {rel[:-3] for rel in rel_paths.values() if rel.endswith(".md")}

    issues: list[LintIssue] = []
    moc_pages = 0
    concept_pages = 0
    indexed_targets: set[str] = set()
    claim_owners: dict[str, str] = {}

    for md_path in md_files:
        rel = rel_paths[md_path]
        text = md_path.read_text(encoding="utf-8", errors="replace")
        fm, body = _split_frontmatter(text)
        is_moc = md_path.name == "index.md" or 'kind: "moc"' in fm
        if is_moc:
            moc_pages += 1
        else:
            concept_pages += 1

        # 1. Frontmatter hygiene
        if not fm:
            issues.append(LintIssue(code="missing_frontmatter", page=rel, detail="Missing YAML frontmatter"))
        else:
            required = ("schema:", "title:", "updated_at:") if is_moc else ("schema:", "title:", "topic:", "updated_at:")
            for req_key in required:
                if not re.search(rf"(?m)^{re.escape(req_key)}", fm):
                    issues.append(
                        LintIssue(
                            code="missing_frontmatter_key",
                            page=rel,
                            detail=f"Missing required frontmatter key {req_key!r}",
                        )
                    )
            if not is_moc and re.search(r'(?m)^status:\s*["\']?proposed["\']?\s*$', fm):
                issues.append(
                    LintIssue(
                        code="stale_proposed_status",
                        page=rel,
                        detail='Promoted OKF page still has status: "proposed" (expected "active")',
                    )
                )

            # Duplicate claim_id check
            for m in _CLAIM_ID_RE.finditer(fm):
                cid = m.group(1)
                prev_page = claim_owners.get(cid)
                if prev_page is not None and prev_page != rel:
                    issues.append(
                        LintIssue(
                            code="duplicate_claim_id",
                            page=rel,
                            detail=f"claim_id {cid!r} also appears in {prev_page}",
                        )
                    )
                else:
                    claim_owners[cid] = rel

        # 2. Link integrity (strip fenced code blocks before scanning prose)
        body_no_code = _FENCE_RE.sub("", body)
        for wl in _WIKILINK_RE.finditer(body_no_code):
            target = wl.group(1).strip()
            if is_moc:
                clean_t = target[:-3] if target.endswith(".md") else target
                indexed_targets.add(clean_t.strip("/"))
            if not _resolve_wikilink(target, okf_dir=okf_dir, all_rel_stems=all_rel_stems):
                issues.append(
                    LintIssue(
                        code="broken_wikilink",
                        page=rel,
                        detail=f"Broken wikilink [[{target}]]",
                    )
                )

        for ml in _MD_LINK_RE.finditer(body_no_code):
            href = ml.group(1).strip()
            if href.startswith(("http://", "https://")):
                continue
            resolved = (md_path.parent / href).resolve()
            try:
                rel_target = resolved.relative_to(okf_dir).as_posix()
            except ValueError:
                issues.append(
                    LintIssue(
                        code="broken_md_link",
                        page=rel,
                        detail=f"Relative link escapes okf/: {href}",
                    )
                )
                continue
            if not resolved.is_file():
                issues.append(
                    LintIssue(
                        code="broken_md_link",
                        page=rel,
                        detail=f"Broken relative markdown link: {href}",
                    )
                )
            elif is_moc and rel_target.endswith(".md"):
                indexed_targets.add(rel_target[:-3])

    # 3. Orphan concept page check
    for md_path in md_files:
        rel = rel_paths[md_path]
        if md_path.name == "index.md":
            continue
        stem = rel[:-3] if rel.endswith(".md") else rel
        if stem not in indexed_targets:
            issues.append(
                LintIssue(
                    code="orphan_page",
                    page=rel,
                    detail=f"Concept page {rel!r} is not linked from any index.md MOC",
                )
            )

    return LintReport(
        okf_dir=str(okf_dir),
        pages_scanned=len(md_files),
        moc_pages=moc_pages,
        concept_pages=concept_pages,
        issues=tuple(issues),
    )
