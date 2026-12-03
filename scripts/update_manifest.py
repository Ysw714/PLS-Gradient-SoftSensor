"""Update checksums after reviewing intentional repository changes."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = {"src", "scripts", "configs", "fixtures", "results", "historical_source", "docs"}
ROOT_FILES = {
    "README.md", "CHANGELOG.md", "VALIDATION.md", "THIRD_PARTY_NOTICES.md",
    "SOURCE_MANIFEST.json", "requirements.txt", "requirements-data.txt",
    ".gitignore", ".gitattributes", "LICENSE", "LICENSE.txt", "LICENSE.md",
}
EXCLUDED = {"__pycache__", ".idea", ".vscode", ".git", ".venv", "venv"}


def main():
    checksums = {}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if EXCLUDED.intersection(relative.parts) or path.name.startswith(".env"):
            continue
        if path.suffix.lower() in {".pyc", ".pyo", ".pem", ".key", ".rdata", ".log"}:
            continue
        if relative.parts[0] not in DIRECTORIES and relative.as_posix() not in ROOT_FILES:
            continue
        checksums[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (ROOT / "FILES_SHA256.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Updated checksums for {len(checksums)} files.")


if __name__ == "__main__":
    main()
