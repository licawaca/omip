"""v1.7 回归验证：左右手清理、无 Space 徽章、淡黄重扒标记设置、五线谱光标对齐、卷帘单排裁切。"""

from __future__ import annotations

import pathlib
import re
import sys
import tempfile
from unittest import mock

from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from midi_ai import config as app_config  # noqa: E402
from midi_ai.config import highlight_repaired_notes_enabled  # noqa: E402
from midi_ai.core.task_runner import TaskRunner  # noqa: E402
from midi_ai.server.app import create_app  # noqa: E402


def test_settings_highlight_repaired_notes_persistence() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_v17_cfg_") as td:
        tmp_settings = pathlib.Path(td) / "settings.json"
        with mock.patch.object(app_config, "SETTINGS_PATH", tmp_settings):
            runner = TaskRunner()
            app = create_app(token="v17-test-token", task_runner=runner, persist_session=False)
            try:
                headers = {"Authorization": "Bearer v17-test-token"}
                client = TestClient(app)
                r_get = client.get("/api/settings", headers=headers)
                assert r_get.status_code == 200
                assert "highlight_repaired_notes" in r_get.json()

                r_on = client.put("/api/settings", headers=headers, json={"highlight_repaired_notes": True})
                assert r_on.status_code == 200
                assert r_on.json()["highlight_repaired_notes"] is True
                assert highlight_repaired_notes_enabled() is True

                r_off = client.put("/api/settings", headers=headers, json={"highlight_repaired_notes": False})
                assert r_off.status_code == 200
                assert r_off.json()["highlight_repaired_notes"] is False
                assert highlight_repaired_notes_enabled() is False
            finally:
                runner.stop()


def test_v17_frontend_hygiene_and_requirements() -> None:
    tb = (ROOT / "frontend" / "src" / "components" / "TransportBar.tsx").read_text(encoding="utf-8")
    deck = (ROOT / "frontend" / "src" / "components" / "StemAuditionDeck.tsx").read_text(encoding="utf-8")
    wf = (ROOT / "frontend" / "src" / "components" / "WaterfallCanvas.tsx").read_text(encoding="utf-8")
    drawer = (ROOT / "frontend" / "src" / "components" / "PostprocessDrawer.tsx").read_text(encoding="utf-8")
    roll = (ROOT / "frontend" / "src" / "components" / "PianoRollCanvas.tsx").read_text(encoding="utf-8")
    score = (ROOT / "frontend" / "src" / "components" / "SheetScoreView.tsx").read_text(encoding="utf-8")
    settings = (ROOT / "frontend" / "src" / "components" / "SettingsPage.tsx").read_text(encoding="utf-8")

    # 1) 试听按钮内不再显示 Space 小字
    assert ">Space<" not in tb and "Space\n" not in tb
    assert ">Space<" not in deck and "Space\n" not in deck

    # 2) 全站工作台彻底移除左右手功能入口
    for forbidden in ("handBoth", "handRight", "handLeft"):
        assert forbidden not in tb
    for forbidden in ("bothHands", "rightHand", "leftHand", "handFilter"):
        assert forbidden not in wf
    for forbidden in ("handsColor", "onSetSelectedHand", "handFilter"):
        assert forbidden not in roll
    for forbidden in ("exportSplitHands", "arrSplitHands", "hasHands"):
        assert forbidden not in drawer

    # 3) 卷帘标尺裁切、淡黄重扒条、前后红区、撤回恢复与单排工具栏
    assert "RULER_H = 26" in roll
    assert "ctx.clip()" in roll
    assert "radarFalsePositiveTip}\n          </div>" not in roll
    assert "stepRedCluster(-1)" in roll and "stepRedCluster(1)" in roll
    assert "findNearestRedClusterIndex" in roll
    assert "repairMarks" in roll
    assert "highlightRepairedNotes" in roll
    assert "h-8 px-2.5" in roll

    # 4) 五线谱光标可见性与逐拍步进
    assert "relative isolate" in score
    assert 'cursorElement.style.zIndex = "5"' in score
    assert "osmdReadyTick" in score
    assert "CurrentRelativeInMeasureTimestamp" in score

    # 5) 设置页常显开关
    assert "highlight_repaired_notes" in settings

    # 6) OJO 红线与零原生 <select> / Skull
    for tsx in (ROOT / "frontend" / "src").rglob("*.tsx"):
        text = tsx.read_text(encoding="utf-8")
        assert "backdrop-blur" not in text, f"发现禁止的 backdrop-blur: {tsx}"
        assert not re.search(r"\bSkull\b", text), f"发现禁止的 Skull 图标: {tsx}"
        code_only = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("//"))
        assert not re.search(r"<select[\s>]", code_only), f"发现原生 <select>: {tsx}"


if __name__ == "__main__":
    test_settings_highlight_repaired_notes_persistence()
    test_v17_frontend_hygiene_and_requirements()
    print("[PASS] test_v1_7_roll_score_polish")
