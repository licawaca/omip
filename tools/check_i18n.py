"""Verify 5-language i18n dictionaries (zh-CN, en, zh-TW, ja, ru) for key & placeholder parity."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
I18N_DIR = ROOT / "frontend" / "src" / "i18n"

FILES = {
    "zh-CN": I18N_DIR / "zh-CN.ts",
    "en": I18N_DIR / "en.ts",
    "zh-TW": I18N_DIR / "zh-TW.ts",
    "ja": I18N_DIR / "ja.ts",
    "ru": I18N_DIR / "ru.ts",
}

KEY_VALUE_RE = re.compile(r'^\s*"([^"]+)"\s*:\s*"((?:\\.|[^"\\])*)"\s*,?\s*$')
PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")


def parse_ts_dict(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    duplicates: list[str] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        m = KEY_VALUE_RE.match(line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        if k in entries:
            duplicates.append(f"{k}@L{lineno}")
        entries[k] = v
    if duplicates:
        raise ValueError(f"{path.name}: duplicate keys found: {duplicates}")
    return entries


def main() -> int:
    parsed: dict[str, dict[str, str]] = {}
    for code, path in FILES.items():
        if not path.exists():
            print(f"[FAIL] Missing i18n file: {path}", file=sys.stderr)
            return 1
        parsed[code] = parse_ts_dict(path)

    base = parsed["zh-CN"]
    base_keys = set(base.keys())
    if not base_keys:
        print("[FAIL] zh-CN.ts parsed 0 keys!", file=sys.stderr)
        return 1

    errors: list[str] = []
    for code, data in parsed.items():
        keys = set(data.keys())
        missing = sorted(base_keys - keys)
        extra = sorted(keys - base_keys)
        if missing:
            errors.append(f"{code}: missing {len(missing)} keys: {missing[:10]}")
        if extra:
            errors.append(f"{code}: extra {len(extra)} keys: {extra[:10]}")

        for k in sorted(base_keys & keys):
            if not data[k].strip():
                errors.append(f"{code}: empty string for key {k!r}")
            expected_ph = sorted(PLACEHOLDER_RE.findall(base[k]))
            actual_ph = sorted(PLACEHOLDER_RE.findall(data[k]))
            if expected_ph != actual_ph:
                errors.append(
                    f"{code}: placeholder mismatch for {k!r}: expected {expected_ph}, got {actual_ph}"
                )

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print(f"[PASS] i18n verified: {len(FILES)} locales x {len(base_keys)} keys, 100% placeholder parity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
