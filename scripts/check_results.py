"""Verify the original experiment exports even when Git converts line endings."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "bcra_r1_202612"


def verify_csv(data: bytes, expected: dict) -> str:
    lf = data.replace(b"\r\n", b"\n")
    for mode, content in (("original", data), ("LF", lf), ("CRLF", lf.replace(b"\n", b"\r\n"))):
        if len(content) == expected["bytes"] and sha256(content).hexdigest() == expected["sha256"]:
            return mode
    raise ValueError("SHA-256 mismatch")


def main():
    manifest = json.loads((ROOT / "csv_checksums_sha256.json").read_text(encoding="utf-8"))
    for name, meta in manifest.items():
        try:
            mode = verify_csv((ROOT / name).read_bytes(), meta)
        except ValueError as exc:
            raise SystemExit(f"{name} failed verification") from exc
        print(f"{name} OK ({mode})")


if __name__ == "__main__":
    main()
