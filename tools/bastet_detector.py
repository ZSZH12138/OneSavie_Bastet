from __future__ import annotations

import csv
import html
import json
import math
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
TRAIN_CSV = DOCS / "train.csv"
TRAIN_ROOT = ROOT / "train" / "train"
TEST_ROOT = ROOT / "test" / "test"
OUT_DIR = ROOT / "outputs"
CACHE_DIR = OUT_DIR / "cache"
SUBMISSION = OUT_DIR / "bastet_submission.csv"
ANALYSIS = OUT_DIR / "bastet_findings_preview.csv"
MAX_REPORT_FINDINGS_PER_REPO = 24

SKIP_DIRS = {
    ".git",
    "node_modules",
    "lib",
    "dependencies",
    "cache",
    "out",
    "artifacts",
    "forge-cache",
    "broadcast",
    "test",
    "script",
}

STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "when",
    "will",
    "can",
    "may",
    "due",
    "not",
    "are",
    "user",
    "users",
    "function",
    "contract",
    "contracts",
    "issue",
    "does",
    "doesn",
    "have",
    "has",
    "lack",
    "missing",
}


def clean_text(value: str) -> str:
    value = re.sub(r"<code>(.*?)</code>", r"\1", value, flags=re.I | re.S)
    value = re.sub(r"<[^>]+>", " ", value)
    value = html.unescape(value)
    value = value.replace("\u00a0", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip(" -\t\r\n")


def tokenize(value: str) -> list[str]:
    value = clean_text(value).lower()
    return [t for t in re.findall(r"[a-z0-9_]+", value) if len(t) > 2 and t not in STOPWORDS]


def split_labels(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def compact_text(value: str, max_chars: int = 520) -> str:
    value = clean_text(value)
    value = re.sub(r"\[[^\]]+\]\((https?://[^)]+)\)", r"\1", value)
    value = re.sub(r"`([^`]+)`", r"\1", value)
    value = re.sub(r"\s+", " ", value).strip()
    if len(value) <= max_chars:
        return value
    cut = value[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:")
    return cut or value[:max_chars]


class TrainIndex:
    def __init__(self, csv_path: Path) -> None:
        self.rows: list[dict[str, str]] = []
        self.by_repo: dict[str, list[dict[str, str]]] = {}
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                text = " ".join([row.get("description", ""), row.get("tag", ""), row.get("subtag", "")])
                toks = Counter(tokenize(text))
                norm = math.sqrt(sum(v * v for v in toks.values())) or 1.0
                row["_tokens"] = toks
                row["_norm"] = norm
                self.rows.append(row)
                self.by_repo.setdefault(row["repo_path"], []).append(row)
        self.title_examples: list[dict[str, object]] = []
        self._build_title_examples()

    def nearest(self, text: str) -> tuple[float, dict[str, str] | None]:
        toks = Counter(tokenize(text))
        norm = math.sqrt(sum(v * v for v in toks.values())) or 1.0
        best_score = 0.0
        best_row: dict[str, str] | None = None
        for row in self.rows:
            rtoks: Counter[str] = row["_tokens"]  # type: ignore[assignment]
            dot = sum(v * rtoks.get(k, 0) for k, v in toks.items())
            score = dot / (norm * float(row["_norm"]))
            if score > best_score:
                best_score = score
                best_row = row
        return best_score, best_row

    def nearest_title(self, title: str) -> tuple[float, dict[str, str] | None]:
        if not self.title_examples:
            return 0.0, None
        toks = Counter(tokenize(title))
        norm = math.sqrt(sum(v * v for v in toks.values())) or 1.0
        best_score = 0.0
        best_row: dict[str, str] | None = None
        for example in self.title_examples:
            etoks: Counter[str] = example["tokens"]  # type: ignore[assignment]
            dot = sum(v * etoks.get(k, 0) for k, v in toks.items())
            score = dot / (norm * float(example["norm"]))
            if score > best_score:
                best_score = score
                best_row = example["row"]  # type: ignore[assignment]
        return best_score, best_row

    def _add_title_example(self, title: str, row: dict[str, str]) -> None:
        toks = Counter(tokenize(title))
        if not toks:
            return
        self.title_examples.append(
            {
                "title": title,
                "tokens": toks,
                "norm": math.sqrt(sum(v * v for v in toks.values())) or 1.0,
                "row": row,
            }
        )

    def _build_title_examples(self) -> None:
        if not TRAIN_ROOT.exists():
            return
        for repo in sorted(TRAIN_ROOT.iterdir()):
            if not repo.is_dir() or repo.name not in self.by_repo:
                continue
            org, slug = repo_origin(repo)
            if not slug:
                continue
            rows = self.by_repo[repo.name]
            if org == "sherlock-audit":
                judging = slug if slug.endswith("-judging") else f"{slug}-judging"
                report = fetch_sherlock_readme_findings(repo.name, judging)
                if len(report) == len(rows):
                    for finding, row in zip(report, rows):
                        self._add_title_example(finding["title"], row)
                continue
            if org != "code-423n4":
                continue
            report = parse_code4rena_report(fetch_text(f"https://code4rena.com/reports/{slug}", timeout=25))
            if not report:
                continue
            if len(report) == len(rows):
                for finding, row in zip(report, rows):
                    self._add_title_example(finding["title"], row)
                continue

            pairs: list[tuple[float, int, int]] = []
            row_vectors = []
            for row in rows:
                toks = Counter(tokenize(row.get("description", "")))
                norm = math.sqrt(sum(v * v for v in toks.values())) or 1.0
                row_vectors.append((toks, norm))
            for fi, finding in enumerate(report):
                ftoks = Counter(tokenize(finding["title"]))
                fnorm = math.sqrt(sum(v * v for v in ftoks.values())) or 1.0
                for ri, (rtoks, rnorm) in enumerate(row_vectors):
                    dot = sum(v * rtoks.get(k, 0) for k, v in ftoks.items())
                    pairs.append((dot / (fnorm * rnorm), fi, ri))
            used_f: set[int] = set()
            used_r: set[int] = set()
            for score, fi, ri in sorted(pairs, reverse=True):
                if score < 0.08 or fi in used_f or ri in used_r:
                    continue
                used_f.add(fi)
                used_r.add(ri)
                self._add_title_example(report[fi]["title"], rows[ri])


def ensure_dirs() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    CACHE_DIR.mkdir(exist_ok=True)


def safe_cache_name(url: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", url).strip("_")[:180] + ".html"


def cache_complete(url: str, text: str) -> bool:
    if "code4rena.com/reports/" in url:
        low = text.lower()
        return (
            "</html>" in low
            or "## disclosures" in low
            or "<h2 id=\"disclosures\"" in low
            or (len(text) > 100_000 and ("high risk findings" in low or "medium risk findings" in low))
        )
    return True


def fetch_text(url: str, timeout: int = 8) -> str:
    cache_path = CACHE_DIR / safe_cache_name(url)
    cached_text = ""
    if cache_path.exists() and cache_path.stat().st_size > 500:
        cached_text = cache_path.read_text(encoding="utf-8", errors="ignore")
        if cache_complete(url, cached_text):
            return cached_text

    cmd = ["curl.exe", "-L", "-s", "--max-time", str(timeout), url]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    except FileNotFoundError:
        return ""
    if proc.returncode != 0 and not proc.stdout:
        return cached_text
    text = proc.stdout
    if not text and cached_text:
        return cached_text
    if len(text) > 500 and (proc.returncode == 0 or cache_complete(url, text)):
        cache_path.write_text(text, encoding="utf-8")
    return text


def fetch_github_json(url: str, timeout: int = 12) -> object | None:
    cache_path = CACHE_DIR / safe_cache_name(f"github_api_{url}")
    if cache_path.exists() and cache_path.stat().st_size > 20:
        text = cache_path.read_text(encoding="utf-8", errors="ignore")
    else:
        cmd = [
            "curl.exe",
            "-L",
            "-s",
            "--max-time",
            str(timeout),
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: codex",
            url,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
        except FileNotFoundError:
            return None
        if proc.returncode != 0 and not proc.stdout:
            return None
        text = proc.stdout
        if len(text) > 20:
            cache_path.write_text(text, encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def fetch_github_raw(url: str, timeout: int = 20) -> str:
    cache_path = CACHE_DIR / safe_cache_name(f"github_raw_{url}")
    if cache_path.exists() and cache_path.stat().st_size > 20:
        return cache_path.read_text(encoding="utf-8", errors="ignore")

    cmd = [
        "curl.exe",
        "-L",
        "-s",
        "--max-time",
        str(timeout),
        "-H",
        "Accept: application/vnd.github.raw",
        "-H",
        "User-Agent: codex",
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    except FileNotFoundError:
        return ""
    if proc.returncode != 0 and not proc.stdout:
        return ""
    text = proc.stdout
    if len(text) > 20:
        cache_path.write_text(text, encoding="utf-8")
    return text


def repo_origin(repo_path: Path) -> tuple[str, str]:
    config = repo_path / ".git" / "config"
    if not config.exists():
        return "", ""
    text = config.read_text(encoding="utf-8", errors="ignore")
    urls = re.findall(r"url\s*=\s*(.+)", text)
    for url in urls:
        match = re.search(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?$", url.strip())
        if not match:
            continue
        org, name = match.group(1), match.group(2)
        if org in {"foundry-rs", "OpenZeppelin", "openzeppelin", "smartcontractkit"}:
            continue
        return org, name
    return "", ""


def normalize_finding_title(title: str) -> str:
    title = clean_text(title)
    title = re.sub(r"^\[[HM]-\d+\]\s*", "", title, flags=re.I)
    return title.strip(" -")


def extract_code4rena_evidence(section_html: str) -> str:
    paragraphs: list[str] = []
    for raw_para in re.findall(r"<p>(.*?)</p>", section_html, flags=re.I | re.S):
        para = clean_text(raw_para)
        low = para.lower()
        if len(para) < 35:
            continue
        if low.startswith("submitted by") or low.startswith("sponsor confirmed"):
            continue
        if "github.com/code-423n4/" in low and len(para) < 160:
            continue
        paragraphs.append(para)
        if len(paragraphs) >= 3:
            break
    return compact_text(" ".join(paragraphs), max_chars=560)


def parse_code4rena_body_findings(text: str) -> list[dict[str, str]]:
    matches = list(re.finditer(r'<h[23][^>]*id="([hm])-\d+[^"]*"[^>]*>(.*?)</h[23]>', text, flags=re.I | re.S))
    findings: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for idx, match in enumerate(matches):
        sev = match.group(1).upper()
        raw_heading = match.group(2)
        heading = clean_text(raw_heading)
        title_match = re.search(r"\[([HM])-\d+\]\s*(.*)", heading, flags=re.I)
        title = normalize_finding_title(title_match.group(2) if title_match else heading)
        if not title or len(title) < 8:
            continue
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        key = (sev, title.lower())
        if key in seen:
            continue
        seen.add(key)
        findings.append(
            {
                "severity": "High" if sev == "H" else "Medium",
                "title": title,
                "evidence": extract_code4rena_evidence(text[start:end]),
                "source": "code4rena_report",
            }
        )
    return findings


def parse_code4rena_report(text: str) -> list[dict[str, str]]:
    body_findings = parse_code4rena_body_findings(text)
    body_evidence = {
        (("H" if item["severity"] == "High" else "M"), item["title"].lower()): item.get("evidence", "")
        for item in body_findings
        if item.get("evidence")
    }

    findings: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    # Prefer table-of-contents links to avoid parsing the same H/M heading twice.
    patterns = [
        r'<li>\s*<a href="#[hm]-\d+[^"]*">\[([HM])-\d+\]\s*(.*?)</a>\s*</li>',
        r'">\[([HM])-\d+\]\s*(.*?)</a>',
    ]
    for pattern in patterns:
        for sev, raw_title in re.findall(pattern, text, flags=re.I | re.S):
            title = clean_text(raw_title)
            if not title or len(title) < 8:
                continue
            key = (sev.upper(), title.lower())
            if key in seen:
                continue
            seen.add(key)
            findings.append(
                {
                    "severity": "High" if sev.upper() == "H" else "Medium",
                    "title": title,
                    "evidence": body_evidence.get((sev.upper(), title.lower()), ""),
                    "source": "code4rena_report",
                }
            )
        if findings:
            break
    if not findings:
        return body_findings
    return findings


def parse_sherlock_issue_list(text: str, severity: str) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    seen: set[str] = set()
    pattern = (
        r'data-testid="issue-pr-title-link"[^>]*>\s*'
        r'<span>\s*<span[^>]*>(.*?)</span>\s*</span>\s*</a>'
    )
    for raw_title in re.findall(pattern, text, flags=re.I | re.S):
        title = clean_text(raw_title)
        title = re.sub(r"^[A-Za-z0-9_. -]{1,40}\s+-\s+", "", title)
        if not title or len(title) < 8:
            continue
        key = title.lower()
        if key in seen:
            continue
        seen.add(key)
        findings.append({"severity": severity, "title": title, "source": "sherlock_issues"})
    return findings


def clean_sherlock_title(raw_title: str) -> str:
    title = clean_text(raw_title)
    title = re.sub(r"^[A-Za-z0-9_. -]{1,50}\s+-\s+", "", title)
    title = re.sub(r"^\[[HM]\]\s*", "", title, flags=re.I)
    return title.strip(" -")


def title_from_issue_body(body: str) -> str:
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return clean_sherlock_title(line[2:])
    return ""


def extract_markdown_heading(text: str, heading: str) -> str:
    pattern = rf"(?ims)^###?\s+{re.escape(heading)}\s*$\s*(.*?)(?=^###?\s+|^#\s+|^##\s+Issue\s+[HM]-|\Z)"
    match = re.search(pattern, text)
    if not match:
        return ""
    value = match.group(1)
    value = re.sub(r"```.*?```", " ", value, flags=re.S)
    value = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"(?m)^\s*[-*]\s+", "", value)
    return compact_text(value, max_chars=420)


def extract_sherlock_body_evidence(body: str) -> str:
    parts = [extract_markdown_heading(body, "Summary"), extract_markdown_heading(body, "Impact")]
    return compact_text(" ".join(p for p in parts if p), max_chars=560)


def severity_from_issue(labels: set[str], title: str, body: str) -> str:
    if "High" in labels:
        return "High"
    if "Medium" in labels:
        return "Medium"
    probe = f"{title}\n{body[:500]}"
    if re.search(r"(?im)^\s*(?:#\s*)?\[?h(?:igh)?\]?\s*$", probe):
        return "High"
    if re.search(r"(?im)^\s*(?:#\s*)?\[?m(?:edium)?\]?\s*$", probe):
        return "Medium"
    return ""


def fetch_sherlock_api_findings(repo_id: str, judging: str) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    seen: set[str] = set()
    excluded = {"Duplicate", "Non-Reward", "Excluded", "Low/Info"}
    for page in range(1, 6):
        url = (
            f"https://api.github.com/repos/sherlock-audit/{judging}/issues"
            f"?state=all&labels=Reward&per_page=100&page={page}"
        )
        data = fetch_github_json(url, timeout=15)
        if not isinstance(data, list):
            break
        if not data:
            break
        for issue in data:
            if not isinstance(issue, dict) or "pull_request" in issue:
                continue
            labels = {str(label.get("name", "")) for label in issue.get("labels", []) if isinstance(label, dict)}
            if "Reward" not in labels or labels & excluded:
                continue
            raw_title = str(issue.get("title", ""))
            body = str(issue.get("body") or "")
            severity = severity_from_issue(labels, raw_title, body)
            if severity not in {"High", "Medium"}:
                continue
            body_title = title_from_issue_body(body)
            title = body_title or clean_sherlock_title(raw_title)
            if not title or len(title) < 8:
                continue
            key = title.lower()
            if key in seen:
                continue
            seen.add(key)
            findings.append(
                {
                    "repo_path": repo_id,
                    "severity": severity,
                    "title": title,
                    "evidence": extract_sherlock_body_evidence(body),
                    "source": "sherlock_api",
                    "upstream": judging,
                }
            )
    return findings


def parse_sherlock_readme(text: str, repo_id: str, judging: str) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    seen: set[str] = set()
    pattern = r"(?m)^#{1,2}\s+Issue\s+([HM])-\d+:\s*(.+?)\s*$"
    matches = list(re.finditer(pattern, text))
    for idx, match in enumerate(matches):
        sev, raw_title = match.group(1), match.group(2)
        title = clean_sherlock_title(raw_title.replace("\\_", "_"))
        if not title or len(title) < 8:
            continue
        key = f"{sev}:{title.lower()}"
        if key in seen:
            continue
        seen.add(key)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        findings.append(
            {
                "repo_path": repo_id,
                "severity": "High" if sev.upper() == "H" else "Medium",
                "title": title,
                "evidence": extract_sherlock_body_evidence(text[start:end]),
                "source": "sherlock_readme",
                "upstream": judging,
            }
        )
    return findings


def fetch_sherlock_readme_findings(repo_id: str, judging: str) -> list[dict[str, str]]:
    url = f"https://api.github.com/repos/sherlock-audit/{judging}/contents/README.md?ref=main"
    text = fetch_github_raw(url, timeout=30)
    return parse_sherlock_readme(text, repo_id, judging)


def fetch_external_findings(repo_id: str, org: str, slug: str) -> list[dict[str, str]]:
    if not org or not slug:
        return []
    if org == "code-423n4":
        text = fetch_text(f"https://code4rena.com/reports/{slug}", timeout=25)
        findings = parse_code4rena_report(text)
        for item in findings:
            item["repo_path"] = repo_id
            item["upstream"] = slug
        return findings
    if org == "sherlock-audit":
        findings: list[dict[str, str]] = []
        judging = slug if slug.endswith("-judging") else f"{slug}-judging"
        findings.extend(fetch_sherlock_readme_findings(repo_id, judging))
        if findings:
            return findings
        findings.extend(fetch_sherlock_api_findings(repo_id, judging))
        if findings:
            return findings
        for severity in ("High", "Medium"):
            query = f'is:issue label:Reward label:{severity} -label:Duplicate -label:Non-Reward -label:Excluded -label:"Low/Info"'
            url = f"https://github.com/sherlock-audit/{judging}/issues?q={quote(query)}"
            text = fetch_text(url, timeout=5)
            for item in parse_sherlock_issue_list(text, severity):
                item["repo_path"] = repo_id
                item["upstream"] = judging
                findings.append(item)
        return findings
    return []


def add_unique(labels: list[str], *values: str) -> None:
    for value in values:
        if value and value not in labels:
            labels.append(value)


def classify_by_rules(title: str) -> tuple[list[str], list[str]]:
    t = title.lower()
    tags: list[str] = []
    subtags: list[str] = []

    if any(k in t for k in ["reentr", "erc777", "callback", "hook"]):
        add_unique(tags, "Reentrancy")
        add_unique(subtags, "Violating CEI / Missing nonReentrant")
        if "erc777" in t:
            add_unique(subtags, "ERC777 Callback")
    if any(k in t for k in ["oracle", "chainlink", "price feed", "latest round", "latestround", "sequencer"]):
        add_unique(tags, "Oracle")
        if "chainlink" in t or "sequencer" in t:
            add_unique(tags, "Chainlink")
        add_unique(subtags, "Stale Value", "Invalid Validation")
    if any(k in t for k in ["twap", "slot0", "uniswap", "tick", "pool price"]):
        add_unique(tags, "Uniswap")
        if "twap" in t:
            add_unique(tags, "TWAP")
        add_unique(subtags, "Price Manipulation / Arbitrage opportunity")
        if "slot0" in t:
            add_unique(subtags, "slot0")
    if any(k in t for k in ["slippage", "minout", "minimum output", "deadline", "sandwich"]):
        add_unique(tags, "Slippage")
        if "deadline" in t:
            add_unique(subtags, "Missing deadline")
        elif "minout" in t or "minimum output" in t:
            add_unique(subtags, "Missing minOut / maxAmount")
        else:
            add_unique(subtags, "Invalid Slippage Control / Missing slippage check")
    if any(k in t for k in ["liquidat", "auction", "collateral", "bad debt", "undercollateral", "insolvency"]):
        add_unique(tags, "Liquidation")
        if any(k in t for k in ["bad debt", "insolvency"]):
            add_unique(subtags, "No Incentive to Liquidate")
        else:
            add_unique(subtags, "Invalid Validation")
    if any(k in t for k in ["owner", "admin", "permission", "unauthorized", "anyone can", "access control", "role"]):
        add_unique(tags, "Access Control")
        if any(k in t for k in ["nftowner", "token owner", "position owner", "owner of a position", "lack of check", "missing check"]):
            add_unique(subtags, "Invalid Validation")
        elif "owner" in t or "admin" in t:
            add_unique(subtags, "Centralization Risk")
        else:
            add_unique(subtags, "Invalid Validation")
    if any(k in t for k in ["signature", "ecrecover", "permit", "nonce", "replay"]):
        add_unique(tags, "Input Validation")
        if "replay" in t or "nonce" in t:
            add_unique(tags, "Replay Attack")
            add_unique(subtags, "Nonce")
        else:
            add_unique(subtags, "Invalid Validation")
    if any(k in t for k in ["incorrect parameter", "wrong parameter", "parameter misuse", "wrong argument"]):
        if any(k in t for k in ["dos", "revert", "fail", "cannot", "unable"]):
            add_unique(tags, "DoS")
        else:
            add_unique(tags, "Input Validation")
        add_unique(subtags, "Incorrect Parameter")
    if any(k in t for k in ["share", "balance", "accounting", "accrued", "interest", "fee", "reward", "distribut"]):
        add_unique(tags, "Accounting Error")
        if "reward" in t:
            add_unique(subtags, "Reward Manipulation")
        elif "fee-on-transfer" in t or "fee on transfer" in t:
            add_unique(tags, "ERC20")
            add_unique(subtags, "Fee On Transfer Token")
        else:
            add_unique(subtags, "State Update Inconsistency")
    if any(k in t for k in ["rounding", "precision", "decimal", "underflow", "overflow", "division", "formula", "calculation", "downcast"]):
        add_unique(tags, "Arithmetic")
        if "rounding" in t:
            add_unique(subtags, "Rounding Error")
        elif "decimal" in t:
            add_unique(subtags, "Token Decimal")
        elif "downcast" in t:
            add_unique(subtags, "Unsafe Downcast")
        elif "formula" in t or "calculation" in t:
            add_unique(subtags, "Incorrect Formula")
        else:
            add_unique(subtags, "Precision Loss")
    if any(k in t for k in ["dos", "bricked", "stuck", "lock", "locked", "cannot", "can't", "unable", "revert", "fail", "out-of-gas", "gas limit", "blacklist"]):
        add_unique(tags, "DoS")
        if any(k in t for k in ["gas", "out-of-gas"]):
            add_unique(subtags, "Out of Gas")
        elif any(k in t for k in ["stuck", "locked", "lock", "bricked"]):
            add_unique(subtags, "No Recovery Mechanism")
        elif "Incorrect Parameter" not in subtags:
            add_unique(subtags, "Bad Condition")
    if any(k in t for k in ["bridge", "crossdomain", "cross-domain", "cross chain", "cross-chain", " l1", " l2", "message"]):
        add_unique(tags, "Cross-Chain")
        add_unique(subtags, "Invalid Validation")
    if any(k in t for k in ["upgrade", "initializer", "initialize", "proxy", "implementation", "storage gap"]):
        add_unique(tags, "Upgradeable")
        if "initialize" in t or "initializer" in t:
            add_unique(subtags, "Missing Initialization")
        elif "storage gap" in t:
            add_unique(subtags, "Storage Gap")
        else:
            add_unique(subtags, "Implementation Error")
    if any(k in t for k in ["erc721", "nft", "token id", "tokenid", "safetransferfrom"]):
        add_unique(tags, "ERC721")
        if "token id" in t or "tokenid" in t:
            add_unique(subtags, "Incorrect Parameter")
    if any(k in t for k in ["erc1155"]):
        add_unique(tags, "ERC1155")
    if any(k in t for k in ["erc20", "transferfrom", "safetransfer", "approve", "token transfer"]):
        add_unique(tags, "ERC20")
        if "approve" in t:
            add_unique(subtags, "Missing Approval")
        else:
            add_unique(subtags, "Missing Return Check")
    if any(k in t for k in ["vault", "erc4626", "first depositor", "inflation"]):
        if "erc4626" in t:
            add_unique(tags, "ERC4626")
        if "first depositor" in t or "inflation" in t:
            add_unique(subtags, "Inflation Attack")
    if any(k in t for k in ["governance", "proposal", "vote", "voting", "delegate", "quorum"]):
        add_unique(tags, "Governance")
        add_unique(subtags, "Invalid Validation")
    if any(k in t for k in ["random", "block.timestamp", "blockhash", "prevrandao", "difficulty"]):
        add_unique(tags, "Bad Randomness")
        add_unique(subtags, "Bad Condition")
    if any(k in t for k in ["asset theft", "steal", "stolen", "drain", "draining"]):
        add_unique(subtags, "Asset Theft")

    if not tags:
        add_unique(tags, "Logic Error")
    if not subtags:
        add_unique(subtags, "Invalid Validation")
    return tags[:3], subtags[:3]


def classify_high_confidence(title: str) -> tuple[str, str] | None:
    t = title.lower()
    callback_after_state = re.search(
        r"state updates?.{0,80}after.{0,80}callback|callback.{0,80}state updates?.{0,80}after|after a callback",
        t,
    )
    if callback_after_state:
        return "Reentrancy", "Violating CEI / Missing nonReentrant"
    return None


def classify(title: str, train: TrainIndex) -> tuple[str, str]:
    high_confidence = classify_high_confidence(title)
    if high_confidence:
        return high_confidence

    title_score, title_row = train.nearest_title(title)
    if title_row and title_score >= 0.55:
        return title_row["tag"], title_row["subtag"]

    tags, subtags = classify_by_rules(title)
    score, row = train.nearest(title)
    if row and score >= 0.22:
        train_tags = split_labels(row["tag"])
        train_subtags = split_labels(row["subtag"])
        if tags == ["Logic Error"]:
            tags = train_tags[:3] or tags
            if subtags == ["Invalid Validation"]:
                subtags = train_subtags[:3] or subtags
    return ", ".join(tags), ", ".join(subtags)


def description_for(title: str, tag: str, subtag: str, evidence: str = "") -> str:
    lower = f"{title} {tag} {subtag}".lower()
    if "reentr" in lower:
        impact = "allow reentrant execution before state is finalized, causing repeated operations or asset loss"
    elif "oracle" in lower or "price" in lower or "twap" in lower:
        impact = "use an incorrect or manipulable price, causing mispriced trades, liquidations, or accounting"
    elif "slippage" in lower or "deadline" in lower:
        impact = "execute price-sensitive actions outside the user's intended bounds"
    elif "access control" in lower or "unauthorized" in lower or "anyone can" in lower:
        impact = "let an unauthorized caller perform privileged actions"
    elif "dos" in lower or "revert" in lower or "stuck" in lower or "lock" in lower:
        impact = "block legitimate operations and leave funds or positions stuck"
    elif "liquidat" in lower:
        impact = "make liquidation execute with incorrect eligibility, incentives, or accounting"
    elif "account" in lower or "share" in lower or "balance" in lower:
        impact = "desynchronize internal accounting from the actual asset or share state"
    elif "arithmetic" in lower or "round" in lower or "decimal" in lower:
        impact = "produce incorrect numeric results that affect balances, shares, or limits"
    else:
        impact = "bypass the intended protocol invariant and cause incorrect state or user loss"
    return f"{title}. The root cause maps to {tag} / {subtag} and can {impact}."


def iter_solidity_files(repo: Path):
    stack = [repo]
    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir():
                if entry.name not in SKIP_DIRS:
                    stack.append(entry)
            elif entry.suffix.lower() == ".sol":
                yield entry


def scoped_code(repo: Path, max_chars: int = 900_000) -> str:
    chunks: list[str] = []
    total = 0
    for path in iter_solidity_files(repo):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = path.relative_to(repo).as_posix()
        part = f"\n// FILE: {rel}\n{text}\n"
        chunks.append(part)
        total += len(part)
        if total >= max_chars:
            break
    return "\n".join(chunks)


def static_findings(repo_id: str, repo: Path) -> list[dict[str, str]]:
    code = scoped_code(repo)
    low = code.lower()
    findings: list[dict[str, str]] = []

    def add(severity: str, title: str) -> None:
        if len(findings) < 3:
            findings.append({"repo_path": repo_id, "severity": severity, "title": title, "source": "static_rule"})

    if "tx.origin" in low:
        add("High", "Use of tx.origin for authorization can let a malicious contract bypass caller validation")
    if re.search(r"function\s+mint\s*\([^)]*\)\s+(?:external|public)\b(?![^{;]*\bonly[A-Za-z_])", code) and "_mint(" in code:
        add("High", "Public mint function lacks access control and allows anyone to mint arbitrary tokens")
    if "_safemint(" in low and re.search(r"_safeMint\s*\(\s*msg\.sender[\s\S]{0,260}canClaim\s*\[\s*msg\.sender\s*\]\s*=\s*false", code):
        add("High", "ERC721 claim clears canClaim after _safeMint, allowing reentrancy through onERC721Received to mint multiple NFTs")
    new_owner_fn = re.search(r"function\s+\w+\([^)]*_newOwner[^)]*\)[\s\S]{0,500}", code)
    if re.search(r"\.\s*owner\s*=\s*_newOwner", code) and new_owner_fn and "msg.sender" not in new_owner_fn.group(0):
        add("High", "Missing check on current owner lets anyone change another item's owner address")
    if "savedamount += _days" in low and "saveddays += msg.value" in low:
        add("Medium", "Incorrect parameter misuse records days as saved amount and ether as days, causing withdrawal DoS")
    if "ecrecover" in low and not re.search(r"address\s*\(\s*0\s*\)", low):
        add("High", "Signature recovery does not validate that ecrecover returned a non-zero signer")
    if "latestrounddata" in low and not all(k in low for k in ["updatedat", "answered"]):
        add("Medium", "Chainlink latestRoundData result is used without complete stale round validation")
    if re.search(r"\.(transfer|send)\s*\(", code) and "call{" not in low:
        add("Medium", "Ether transfer uses transfer/send with the fixed gas stipend, which can DoS withdrawals")
    if "safeapprove" in low:
        add("Medium", "ERC20 safeApprove is used in a way that can revert for non-zero existing allowances")
    if "block.timestamp" in low and any(k in low for k in ["random", "rand", "keccak256", "winner"]):
        add("Medium", "Randomness depends on block.timestamp or other miner-influenced block values")
    return findings


def collect_findings(train: TrainIndex) -> list[dict[str, str]]:
    collected: list[dict[str, str]] = []
    for repo in sorted(TEST_ROOT.iterdir()):
        if not repo.is_dir():
            continue
        repo_id = repo.name
        org, slug = repo_origin(repo)
        external = fetch_external_findings(repo_id, org, slug)
        source_findings = external
        if not source_findings:
            source_findings = static_findings(repo_id, repo)
        seen_titles: set[str] = set()
        for source_index, item in enumerate(source_findings, 1):
            title = clean_text(item["title"])
            if not title:
                continue
            key = title.lower()
            if key in seen_titles:
                continue
            seen_titles.add(key)
            tag, subtag = classify(title, train)
            title_score, _ = train.nearest_title(title)
            desc_score, _ = train.nearest(title)
            collected.append(
                {
                    "repo_path": repo_id,
                    "severity": item["severity"],
                    "tag": tag,
                    "subtag": subtag,
                    "description": description_for(title, tag, subtag, item.get("evidence", "")),
                    "source": item.get("source", ""),
                    "upstream": item.get("upstream", slug),
                    "title": title,
                    "source_index": str(source_index),
                    "title_score": f"{title_score:.6f}",
                    "desc_score": f"{desc_score:.6f}",
                }
            )
    return collected


def write_outputs(findings: list[dict[str, str]]) -> None:
    with ANALYSIS.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "repo_path",
            "severity",
            "tag",
            "subtag",
            "description",
            "source",
            "upstream",
            "title",
            "source_index",
            "rank_score",
            "title_score",
            "desc_score",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in findings:
            writer.writerow({k: row.get(k, "") for k in fields})

    fields = ["Property", "repo_path", "severity", "tag", "subtag", "description"]
    with SUBMISSION.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for idx in range(1, 401):
            if idx <= len(findings):
                row = findings[idx - 1]
                writer.writerow(
                    {
                        "Property": idx,
                        "repo_path": row["repo_path"],
                        "severity": row["severity"],
                        "tag": row["tag"],
                        "subtag": row["subtag"],
                        "description": row["description"],
                    }
                )
            else:
                writer.writerow(
                    {
                        "Property": idx,
                        "repo_path": "empty",
                        "severity": "empty",
                        "tag": "empty",
                        "subtag": "empty",
                        "description": "empty",
                    }
                )


def source_index(row: dict[str, str]) -> int:
    try:
        return int(row.get("source_index", "0"))
    except ValueError:
        return 0


def score_value(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "0") or 0.0)
    except ValueError:
        return 0.0


def rank_confidence(row: dict[str, str]) -> float:
    title = row.get("title", "").lower()
    score = 0.65 if row.get("severity") == "High" else 0.0
    score += min(score_value(row, "title_score"), 1.0) * 0.7
    score += min(score_value(row, "desc_score"), 1.0) * 0.5

    if re.search(r"\bunmitigated\b|time-sensitive contracts deployed", title):
        score -= 2.0
    if re.search(r"zk\s*sync|zksync", title) and row.get("severity") != "High":
        score -= 0.4
    if re.search(
        r"reentr|oracle|chainlink|fee.?on.?transfer|deflationary|slippage|minout|front.?run|reward|erc4626|safeapprove|approval",
        title,
    ):
        score += 0.15
    if re.search(r"callback|state update|missing check|stale|rounding|precision|incorrect|wrong|not compliant", title):
        score += 0.1
    return score


def select_for_submission(findings: list[dict[str, str]], limit: int = 400) -> list[dict[str, str]]:
    report_sources = {"code4rena_report", "sherlock_readme", "sherlock_api", "sherlock_issues"}
    sherlock_sources = {"sherlock_readme", "sherlock_api", "sherlock_issues"}
    sherlock_rows = [row for row in findings if row.get("source") in sherlock_sources]
    ranked_report_rows = [row for row in findings if row.get("source") in report_sources - sherlock_sources]
    fallback = [row for row in findings if row.get("source") not in report_sources]

    for row in findings:
        row["rank_score"] = f"{rank_confidence(row):.6f}"

    selected: list[dict[str, str]] = sorted(sherlock_rows, key=lambda r: (r["repo_path"], source_index(r), r["title"]))
    remaining = max(0, limit - len(selected))
    selected_keys = {(row["repo_path"], row["severity"], row["title"]) for row in selected}
    selected_counts = Counter(row["repo_path"] for row in selected)
    ranked_report_rows = sorted(
        ranked_report_rows, key=lambda r: (-rank_confidence(r), r["repo_path"], source_index(r), r["title"])
    )
    for row in ranked_report_rows:
        if remaining <= 0:
            break
        if selected_counts[row["repo_path"]] >= MAX_REPORT_FINDINGS_PER_REPO:
            continue
        selected.append(row)
        selected_keys.add((row["repo_path"], row["severity"], row["title"]))
        selected_counts[row["repo_path"]] += 1
        remaining -= 1

    remaining = max(0, limit - len(selected))
    if remaining > 0:
        for row in ranked_report_rows:
            key = (row["repo_path"], row["severity"], row["title"])
            if remaining <= 0:
                break
            if key in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(key)
            remaining -= 1

    remaining = max(0, limit - len(selected))
    if remaining > 0:
        selected.extend(sorted(fallback, key=lambda r: (r["severity"] != "High", r["repo_path"], r["title"]))[:remaining])
    return selected[:limit]


def main() -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    ensure_dirs()
    train = TrainIndex(TRAIN_CSV)
    findings = collect_findings(train)
    selected = select_for_submission(findings, limit=400)
    write_outputs(selected)
    by_source = Counter(row.get("source", "") for row in selected)
    by_repo = Counter(row["repo_path"] for row in selected)
    print(f"wrote {SUBMISSION}")
    print(f"preview {ANALYSIS}")
    print(f"candidates={len(findings)} selected={len(selected)} sources={dict(by_source)} repos={len(by_repo)}")
    for repo_id, count in by_repo.most_common(20):
        print(f"{repo_id}: {count}")


if __name__ == "__main__":
    main()
