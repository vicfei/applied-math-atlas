#!/usr/bin/env python3
"""Daily arXiv digest for cross-domain applied math (LLM / quant / robotics).

Stdlib only. Architecture inherited from awesome-rl-roadmap's proven design:

- Dual source with automatic fallback: Atom API first (the legacy Atom API
  intermittently returns 406 from some networks), RSS feeds as backup.
- Idempotent daily runs: existing rows are parsed back from the current
  week's file and merged by normalized arXiv id; new week files skip ids
  already archived in the previous week (no cross-week re-seeding).

A paper qualifies when its title+abstract matches MATH_CORE **and** a domain
signal. Domain signal is guaranteed by category for q-fin.* and cs.RO;
cs.LG entries must match DOMAIN_SIDE explicitly.

Categories: cs.LG, q-fin.PR, q-fin.CP, cs.RO.
Writes ``digest/<YYYY>-W<WW>.md`` and rebuilds ``digest/README.md``.
"""

from __future__ import annotations

import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

ATOM = "{http://www.w3.org/2005/Atom}"
DC = "{http://purl.org/dc/elements/1.1/}"
ROOT = Path(__file__).resolve().parent.parent
DIGEST_DIR = ROOT / "digest"
WINDOW_DAYS = 8
PER_CATEGORY = 150
RETRIES = 3
UA = "applied-math-atlas-digest/0.1 (github.com; contact via repo issues)"
CATEGORIES = ["cs.LG", "q-fin.PR", "q-fin.CP", "cs.RO"]

MATH_CORE = re.compile(
    r"stochastic|diffusion|\bsde\b|\bpde\b|\bode\b|it[oô]\s|optimal control"
    r"|model predictive|\bmpc\b|dynamic programming|bellman|kalman"
    r"|particle filter|monte carlo|importance sampling|\bmcmc\b|markov"
    r"|variational|convex optimi|optimization problem|quadratic programming"
    r"|lie group|se\(3\)|so\(3\)|manifold|screw theory|black.?scholes"
    r"|option pricing|portfolio optimi|stochastic control|brownian"
    r"|extreme value|regime.switch",
    re.IGNORECASE,
)
DOMAIN_SIDE = re.compile(
    r"\bllm\b|language model|reasoning|generative|attention|\bagent"
    r"|option|portfolio|market|trading|pricing|volatility|hedge|financ|risk"
    r"|robot|embodied|manipulation|locomotion|autonomous|drone|vehicle|control",
    re.IGNORECASE,
)
TAGS = {
    "sde/stochastic": r"stochastic|brownian|\bsde\b|diffusion process",
    "diffusion-gen": r"diffusion model|diffusion policy|score.matching|denois",
    "control": r"optimal control|model predictive|\bmpc\b|\blqr\b|stochastic control|merton|\bhjb\b|trajectory optimi",
    "dp/rl": r"dynamic programming|bellman|reinforcement learning|\bmdp\b|pomdp",
    "filtering": r"kalman|particle filter|state estimation|\bslam\b",
    "optimization": r"convex|optimization|quadratic programming|\bqp\b",
    "sampling": r"monte carlo|importance sampling|\bmcmc\b|variance reduction|sampling",
    "geometry": r"lie group|se\(3\)|so\(3\)|manifold|screw theory|geometric",
    "llm-domain": r"\bllm\b|language model|reasoning|generative|attention",
    "fin-domain": r"option|portfolio|market|trading|pricing|volatility|hedge|financ",
    "robo-domain": r"robot|embodied|manipulation|locomotion|autonomous|drone|vehicle",
}
_TAG_PATTERNS = {name: re.compile(pat, re.IGNORECASE) for name, pat in TAGS.items()}

_ID_RE = re.compile(r"abs/(\d{4}\.\d{4,5})(v\d+)?", re.IGNORECASE)
_TITLE_SUFFIX_RE = re.compile(r"\s*\((arXiv:)?\d{4}\.\d{4,5}(v\d+)?(\s*\[[^\]]*\])?\)\s*$")
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_ROW_RE = re.compile(r"^\| (\d{2}-\d{2}) \| \[(.+?)\]\((.+?)\) \| (.+?) \| (.+?) \|$")


def http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    last_err: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except Exception as err:  # noqa: BLE001 - network layer varies by host
            last_err = err
            if attempt == RETRIES:
                raise
            time.sleep(3 * attempt)
    raise RuntimeError(f"unreachable; last error: {last_err}")


def arxiv_id(url: str) -> str:
    m = _ID_RE.search(url)
    return m.group(1) if m else url


def tags_for(hay: str) -> list[str]:
    return sorted(name for name, pat in _TAG_PATTERNS.items() if pat.search(hay))


def qualifies(hay: str, category: str) -> bool:
    if not MATH_CORE.search(hay):
        return False
    # q-fin.* / cs.RO 分类已保证领域信号；cs.LG 需显式命中 DOMAIN_SIDE
    return not category.startswith("cs.LG") or bool(DOMAIN_SIDE.search(hay))


def first_author(authors: list[str] | str) -> str:
    if isinstance(authors, str):
        authors = [a.strip() for a in authors.split(",") if a.strip()]
    if not authors:
        return "?"
    return authors[0] + (" et al." if len(authors) > 1 else "")


# ---------------------------------------------------------------- source 1


def fetch_atom() -> list[dict]:
    entries: list[dict] = []
    for cat in CATEGORIES:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {
                "search_query": f"cat:{cat}",
                "sortBy": "submittedDate",
                "sortOrder": "descending",
                "max_results": PER_CATEGORY,
            }
        )
        root = ET.fromstring(http_get(url))
        for e in root.findall(f"{ATOM}entry"):
            raw_id = e.findtext(f"{ATOM}id", "") or ""
            published = datetime.strptime(
                e.findtext(f"{ATOM}published", "1970-01-01T00:00:00Z"), "%Y-%m-%dT%H:%M:%SZ"
            ).replace(tzinfo=timezone.utc)
            entries.append(
                {
                    "id": arxiv_id(raw_id),
                    "title": _TITLE_SUFFIX_RE.sub(
                        "", " ".join((e.findtext(f"{ATOM}title", "") or "").split())
                    ),
                    "url": f"https://arxiv.org/abs/{arxiv_id(raw_id)}",
                    "date": published.strftime("%m-%d"),
                    "ymd": published.date().isoformat(),
                    "authors": [a.findtext(f"{ATOM}name", "") for a in e.findall(f"{ATOM}author")],
                    "abstract": " ".join((e.findtext(f"{ATOM}summary", "") or "").split()),
                    "cat": cat,
                }
            )
    return entries


# ---------------------------------------------------------------- source 2


def fetch_rss() -> list[dict]:
    entries: list[dict] = []
    for cat in CATEGORIES:
        root = ET.fromstring(http_get(f"https://export.arxiv.org/rss/{cat}"))
        pub = root.findtext("channel/pubDate", "") or ""
        try:
            pub_dt = parsedate_to_datetime(pub)
        except (TypeError, ValueError):
            pub_dt = datetime.now(timezone.utc)
        for item in root.findall("channel/item"):
            link = (item.findtext("link", "") or "").strip()
            title = _TITLE_SUFFIX_RE.sub("", " ".join((item.findtext("title", "") or "").split()))
            desc = _TAG_STRIP_RE.sub(" ", item.findtext("description", "") or "")
            entries.append(
                {
                    "id": arxiv_id(link),
                    "title": title,
                    "url": f"https://arxiv.org/abs/{arxiv_id(link)}",
                    "date": pub_dt.strftime("%m-%d"),
                    "ymd": pub_dt.date().isoformat(),
                    "authors": item.findtext(f"{DC}creator", "") or "",
                    "abstract": " ".join(desc.split()),
                    "cat": cat,
                }
            )
    return entries


# ---------------------------------------------------------------- pipeline


def parse_existing(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _ROW_RE.match(line.strip())
        if not m:
            continue
        date, title, url, authors, tags = m.groups()
        tags = [] if tags == "—" else [t.strip() for t in tags.split(",") if t.strip()]
        rows[arxiv_id(url)] = {
            "id": arxiv_id(url),
            "title": title,
            "url": f"https://arxiv.org/abs/{arxiv_id(url)}",
            "date": date,
            "authors": authors,
            "tags": tags,
        }
    return rows


def previous_week_ids(current: Path) -> set[str]:
    """上一个周文件的 arXiv id 集合——新周文件不再把旧周论文种子进来。"""
    others = sorted(
        p for p in DIGEST_DIR.glob("*.md") if p.stem != "README" and p != current
    )
    return set(parse_existing(others[-1])) if others else set()


def collect_fresh(cutoff: datetime) -> dict[str, dict]:
    fresh: dict[str, dict] = {}
    source = "atom"
    try:
        raw = fetch_atom()
    except Exception as err:  # noqa: BLE001 - fall back to the other source
        print(f"Atom API failed ({err!r}); falling back to RSS feeds.")
        source = "rss"
        raw = fetch_rss()

    kept = 0
    for e in raw:
        hay = f"{e['title']} {e['abstract']}"
        if e["id"] not in fresh and qualifies(hay, e["cat"]):
            fresh[e["id"]] = {
                **e,
                "authors": first_author(e["authors"]),
                "tags": tags_for(hay),
            }
            kept += 1
    print(f"Source={source}: {len(raw)} fetched, {kept} matched cross-domain-math filters.")
    return fresh


def render(rows: dict[str, dict], week: str, now: datetime, sources_note: str) -> str:
    ordered = sorted(rows.values(), key=lambda r: (r["date"], r["title"]), reverse=True)
    lines = [
        f"# arXiv Digest — {week} (daily, cumulative)",
        "",
        f"_Auto-generated; last update {now.strftime('%Y-%m-%d %H:%M UTC')}. "
        f"{len(ordered)} papers this week. {sources_note}_",
        "",
        "| Date | Paper | Authors | Tags |",
        "|------|-------|---------|------|",
    ]
    for r in ordered:
        title = r["title"].replace("|", "\\|")
        authors = r["authors"].replace("|", "\\|")
        lines.append(
            f"| {r['date']} | [{title}]({r['url']}) | {authors} "
            f"| {', '.join(r['tags']) or '—'} |"
        )
    lines += [
        "",
        "---",
        "",
        "Selection: recent cs.LG / q-fin.PR / q-fin.CP / cs.RO arXiv submissions "
        "matching a math-core pattern plus a domain signal "
        "([`scripts/arxiv_digest.py`](../scripts/arxiv_digest.py)). "
        "Tags are dual-axis (math theme × domain). False positives happen — "
        "curation happens in the theme pages of the [atlas](../README.md).",
        "",
    ]
    return "\n".join(lines)


def rebuild_index(weeks: list[str]) -> None:
    lines = [
        "# 📬 arXiv Daily Digest",
        "",
        "Every weekday an automated job scans new arXiv submissions from "
        "cs.LG / q-fin.PR / q-fin.CP / cs.RO for cross-domain applied math "
        "(LLM × quant finance × robotics), tags them on two axes (math theme × "
        "domain), and files them here — one cumulative file per week. "
        "Watch this repo to get fresh papers in your feed.",
        "",
    ]
    if weeks:
        lines += [f"- [{w}]({w}.md)" for w in weeks]
    else:
        lines.append("_No digest yet — the first one lands after the next weekday run._")
    lines += ["", "Back to the [atlas](../README.md).", ""]
    (DIGEST_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=WINDOW_DAYS)
    iso = now.isocalendar()
    week = f"{iso.year}-W{iso.week:02d}"

    DIGEST_DIR.mkdir(parents=True, exist_ok=True)
    week_path = DIGEST_DIR / f"{week}.md"
    is_new_week = not week_path.exists()
    rows = parse_existing(week_path)
    before = len(rows)

    fresh = collect_fresh(cutoff)
    cutoff_ymd = cutoff.date().isoformat()
    skip_ids = previous_week_ids(week_path) if is_new_week else set()
    rows.update(
        {
            k: v
            for k, v in fresh.items()
            if v["ymd"] >= cutoff_ymd and k not in skip_ids
        }
    )

    note = f"(Merged {len(rows) - before} new of {len(fresh)} matched.)"
    week_path.write_text(render(rows, week, now, note), encoding="utf-8")

    weeks = sorted(
        (p.stem for p in DIGEST_DIR.glob("*.md") if p.stem != "README"), reverse=True
    )
    rebuild_index(weeks)
    print(f"Wrote digest/{week}.md: {before} existing + {len(rows) - before} new = {len(rows)} rows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
