from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "resources" / "base_submission.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "submission.csv"
TRAIN_CSV = ROOT / "docs" / "train.csv"
TEST_ROOT = ROOT / "test" / "test"
FIELDS = ["Property", "repo_path", "severity", "tag", "subtag", "description"]


# Conservative, manually reviewed corrections keyed by stable submission Property.
# repo_path is checked before each patch to prevent accidental application after drift.
PATCHES: dict[str, dict[str, str]] = {
    "14": {"repo_path": "4ef0b4d678ab", "tag": "ERC777, Reentrancy", "subtag": "ERC777 Callback, Violating CEI / Missing nonReentrant"},
    "35": {"repo_path": "d9b35c0c87a4", "tag": "Access Control", "subtag": "Missing Initialization"},
    "37": {"repo_path": "e0d2d83ea351", "tag": "ERC4626", "subtag": "Inflation Attack"},
    "47": {"repo_path": "099243e83259", "tag": "Reentrancy", "subtag": "Violating CEI / Missing nonReentrant"},
    "50": {"repo_path": "099243e83259", "tag": "Reentrancy", "subtag": "Violating CEI / Missing nonReentrant"},
    "52": {"repo_path": "198fa93fabdd", "tag": "Pause", "subtag": "State Update Inconsistency"},
    "59": {"repo_path": "2c5e13b4e147", "tag": "Access Control", "subtag": "Centralization Risk"},
    "61": {"repo_path": "2c5e13b4e147", "subtag": "Fee On Transfer Token"},
    "62": {"repo_path": "2c5e13b4e147", "tag": "Pause", "subtag": "Missing Functionality"},
    "69": {"repo_path": "4ef0b4d678ab", "tag": "Slippage", "subtag": "Missing deadline"},
    "70": {"repo_path": "4ef0b4d678ab", "tag": "Arithmetic", "subtag": "Token Decimal"},
    "83": {"repo_path": "8f18f7d5c396", "subtag": "Fee On Transfer Token"},
    "96": {"repo_path": "a1ee58021528", "tag": "Access Control", "subtag": "Invalid Validation"},
    "97": {"repo_path": "a1ee58021528", "tag": "Access Control", "subtag": "Bypass Mechanism"},
    "134": {"repo_path": "dd17040a53bc", "tag": "Slippage", "subtag": "Missing deadline"},
    "185": {"repo_path": "7100a75d6ebd", "tag": "Chainlink", "subtag": "Missing Return Check"},
    "214": {"repo_path": "099243e83259", "tag": "Reentrancy", "subtag": "Violating CEI / Missing nonReentrant"},
    "215": {"repo_path": "e0d2d83ea351", "tag": "Access Control", "subtag": "Invalid Validation"},
    "222": {"repo_path": "e0d2d83ea351", "tag": "Access Control", "subtag": "Invalid Validation"},
    "224": {"repo_path": "099243e83259", "tag": "Reentrancy", "subtag": "Violating CEI / Missing nonReentrant"},
    "297": {"repo_path": "4ef0b4d678ab", "tag": "Arithmetic", "subtag": "Rounding Error"},
    "301": {"repo_path": "af8e4af75dc2", "tag": "Arithmetic", "subtag": "Token Decimal"},
    "304": {"repo_path": "af8e4af75dc2", "tag": "Oracle", "subtag": "Price Manipulation / Arbitrage opportunity"},
    "306": {"repo_path": "af8e4af75dc2", "tag": "DoS", "subtag": "Front Run"},
    "311": {"repo_path": "af8e4af75dc2", "tag": "Oracle", "subtag": "Stale Value"},
    "318": {"repo_path": "d9b35c0c87a4", "tag": "Access Control", "subtag": "Missing Initialization"},
    "330": {"repo_path": "af8e4af75dc2", "tag": "ERC20", "subtag": "Missing Return Check"},
    "335": {"repo_path": "e0d2d83ea351", "tag": "Access Control", "subtag": "Invalid Validation"},
    "346": {"repo_path": "e0d2d83ea351", "tag": "Access Control", "subtag": "Centralization Risk"},
}


def split_labels(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        return list(reader)


def allowed_labels() -> tuple[set[str], set[str], set[str]]:
    tags: set[str] = set()
    subtags: set[str] = set()
    severities: set[str] = set()
    with TRAIN_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            tags.update(split_labels(row["tag"]))
            subtags.update(split_labels(row["subtag"]))
            severities.add(row["severity"])
    return tags, subtags, severities


def apply_patches(rows: list[dict[str, str]]) -> None:
    by_property = {row["Property"]: row for row in rows}
    for property_id, patch in PATCHES.items():
        row = by_property.get(property_id)
        if row is None:
            raise ValueError(f"Patch target Property {property_id} is missing")
        expected_repo = patch["repo_path"]
        if row["repo_path"] != expected_repo:
            raise ValueError(
                f"Patch target drift at Property {property_id}: "
                f"expected {expected_repo}, found {row['repo_path']}"
            )
        for field in ("severity", "tag", "subtag", "description"):
            if field in patch:
                row[field] = patch[field]


def validate(rows: list[dict[str, str]]) -> None:
    if len(rows) != 400:
        raise ValueError(f"Submission must contain 400 rows, found {len(rows)}")

    expected_properties = [str(index) for index in range(1, 401)]
    properties = [row["Property"] for row in rows]
    if properties != expected_properties:
        raise ValueError("Property must be the ordered sequence 1..400")

    test_repos = {path.name for path in TEST_ROOT.iterdir() if path.is_dir()}
    tags, subtags, severities = allowed_labels()
    seen_rows: set[tuple[str, ...]] = set()

    for row in rows:
        property_id = row["Property"]
        if row["repo_path"] not in test_repos:
            raise ValueError(f"Unknown repo_path at Property {property_id}: {row['repo_path']}")
        if row["severity"] not in severities:
            raise ValueError(f"Unknown severity at Property {property_id}: {row['severity']}")
        if not row["description"].strip():
            raise ValueError(f"Empty description at Property {property_id}")
        for tag in split_labels(row["tag"]):
            if tag not in tags:
                raise ValueError(f"Unknown tag at Property {property_id}: {tag}")
        for subtag in split_labels(row["subtag"]):
            if subtag not in subtags:
                raise ValueError(f"Unknown subtag at Property {property_id}: {subtag}")

        key = tuple(row[field] for field in FIELDS[1:])
        if key in seen_rows:
            raise ValueError(f"Duplicate finding at Property {property_id}")
        seen_rows.add(key)


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and validate the packaged Bastet submission")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_csv(args.input.resolve())
    apply_patches(rows)
    validate(rows)
    output = args.output.resolve()
    write_csv(output, rows)
    print(f"wrote={output}")
    print(f"rows={len(rows)} patches={len(PATCHES)} sha256={sha256(output)}")


if __name__ == "__main__":
    main()
