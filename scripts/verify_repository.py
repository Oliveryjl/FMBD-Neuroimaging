from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache"}
TEXT_SUFFIXES = {".csv", ".json", ".md", ".py", ".txt", ".yaml", ".yml"}
FORBIDDEN_SUFFIXES = {
    ".ckpt", ".dcm", ".joblib", ".key", ".nii", ".npy", ".npz", ".pem",
    ".pickle", ".pkl", ".pt", ".pth", ".tex",
}
FORBIDDEN_NAMES = {".env", "credentials.json", "secrets.json"}
PATTERNS = {
    "ADNI-style participant identifier": re.compile(r"\b\d{3}_S_\d{4}\b"),
    "Windows user path": re.compile(r"(?i)\b[A-Z]:[\\/]Users[\\/]"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def repository_files() -> list[Path]:
    return sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file() and not any(part in SKIP_DIRS for part in path.parts)
    )


def main() -> int:
    errors: list[str] = []
    files = repository_files()

    required = {
        ROOT / "README.md",
        ROOT / "DATA_NOTICE.md",
        ROOT / "requirements.txt",
        ROOT / "scripts" / "run_fmbd_paper_experiment.py",
        ROOT / "scripts" / "run_submission_smoke_test.py",
        ROOT / "tests" / "test_paper_pipeline.py",
    }
    for path in sorted(required):
        if path not in files:
            errors.append(f"missing required file: {path.relative_to(ROOT)}")

    for path in files:
        relative = path.relative_to(ROOT)
        lower_name = path.name.lower()
        lower_suffixes = "".join(path.suffixes).lower()
        if lower_name in FORBIDDEN_NAMES:
            errors.append(f"forbidden secret/configuration file: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or lower_suffixes == ".nii.gz":
            errors.append(f"forbidden data/model/manuscript file: {relative}")
        if path.stat().st_size > 10 * 1024 * 1024:
            errors.append(f"file exceeds 10 MiB release limit: {relative}")
        if path.suffix.lower() not in TEXT_SUFFIXES and lower_name not in {
            ".gitattributes", ".gitignore",
        }:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"text file is not UTF-8: {relative}")
            continue
        for label, pattern in PATTERNS.items():
            if pattern.search(content):
                errors.append(f"{label} found in {relative}")

    manifest = ROOT / "MANIFEST.sha256"
    if manifest.exists():
        expected: dict[str, str] = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split("  ", 1)
            expected[name] = digest
        for name, digest in expected.items():
            path = ROOT / name
            if not path.is_file():
                errors.append(f"manifest entry is missing: {name}")
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != digest:
                errors.append(f"manifest hash mismatch: {name}")

    if errors:
        print("Repository verification: FAIL", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(f"Repository verification: PASS ({len(files)} files checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
