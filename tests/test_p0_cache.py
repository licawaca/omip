"""P0-7 缓存统计与安全清理回归。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p0_cache.py
"""

from __future__ import annotations

import os
import sys
import pathlib
import tempfile
import time

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.core.cache import clean_cache, format_size, scan_cache  # noqa: E402


def _touch(path: pathlib.Path, size: int, old: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    if old:
        ts = time.time() - 3600
        os.utime(path, (ts, ts))


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td) / "output"

        _touch(out / "stems" / "song" / "drums.wav", 100)
        _touch(out / "stems" / "song" / "bass.wav", 150)
        _touch(out / "song_transkun_t0001_raw.mid", 200)
        _touch(out / "song_transkun_t0001_preview.wav", 300)
        _touch(out / "song_transkun_t0001_raw_preview.wav", 350)

        # 用户文件：任何清理都不得删除
        user_wav = out / "my_recording.wav"
        user_mid = out / "my_export.mid"
        user_sf = out / "my_soundfont.sf2"
        for path, size in ((user_wav, 400), (user_mid, 500), (user_sf, 600)):
            _touch(path, size)

        report = scan_cache(out)
        assert report.categories["separation"].count == 2, report.categories["separation"]
        assert report.categories["transcription"].count == 1
        assert report.categories["render"].count == 2
        assert report.categories["separation"].size == 250
        assert format_size(250).endswith("B")
        print("  缓存扫描分类：PASS")

        protected = str(out / "song_transkun_t0001_preview.wav")
        clean = clean_cache(
            out,
            categories=["separation", "transcription", "render"],
            protected_paths=[protected],
            min_age_seconds=60,
        )
        assert clean.ok, clean.failed
        assert clean.removed_count == 4, clean.removed_count  # 2 stems + raw.mid + raw_preview
        assert not (out / "stems" / "song" / "drums.wav").exists()
        assert not (out / "song_transkun_t0001_raw.mid").exists()
        assert (out / "song_transkun_t0001_preview.wav").exists(), "受保护的当前试听必须保留"
        assert any("正在使用" in reason for _path, reason in clean.skipped), clean.skipped

        for path in (user_wav, user_mid, user_sf):
            assert path.exists(), f"用户文件被误删：{path}"
        print("  安全清理与用户文件保护：PASS")

        # 空目录应被回收
        assert not (out / "stems" / "song").exists()
        print("  空目录回收：PASS")

    print("P0-7 缓存回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
