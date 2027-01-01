"""LED 映射、DSH 灯语优先级、无串口/无摄像头降级与 Hub API 集成测试。"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from keyuyu_hub.main import create_app
from keyuyu_hub.providers.led import compute_led_frame, mood_to_rgb


def test_led_mood_activity_and_alert_mapping():
    c_sad = mood_to_rgb(-0.8)
    c_happy = mood_to_rgb(0.8)
    assert c_sad[2] > c_happy[2]  # 难过偏冷蓝，开心偏暖粉

    # 免打扰期间应柔和降亮
    f_normal = compute_led_frame(
        now=100.0,
        mind={"valence": 0.3, "energy": 0.8},
        activity={"category": "coding", "dnd_active": False, "dnd_reason": ""},
    )
    f_dnd = compute_led_frame(
        now=100.0,
        mind={"valence": 0.3, "energy": 0.8},
        activity={"category": "coding", "dnd_active": True, "dnd_reason": "deep_focus"},
    )
    assert f_dnd["bri"] < f_normal["bri"]

    # DSH 告警灯语覆盖基础氛围
    f_alert = compute_led_frame(
        now=100.0,
        mind={"valence": 0.3, "energy": 0.8},
        activity={"category": "coding", "dnd_active": False},
        alert={"kind": "approval", "color": (255, 0, 0), "wave": "flash", "hz": 4.0, "bri": 255, "until": 200.0},
    )
    assert f_alert["mode"] == "alert:approval"
    assert f_alert["color"] == [255, 0, 0]


def test_hub_fastapi_health_and_graceful_degradation(tmp_path: Path):
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "keyuyu.example.toml").write_text(
        '[hub]\ndata_dir = "data"\nassets_dir = "assets"\n'
        '[activity]\nenabled = false\n'
        '[led]\nprovider = "disabled"\n'
        '[vision]\nprovider = "null"\n'
        '[asr]\nprovider = "disabled"\n'
        '[tts]\nprovider = "disabled"\n',
        encoding="utf-8",
    )
    app = create_app(home=tmp_path)
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["ok"] is True
        assert body["providers"]["vision"]["ok"] is True
        assert body["providers"]["led"]["degraded"] is True

        st = client.get("/api/state")
        assert st.status_code == 200
        assert "zone_presets" in st.json()

        # 订阅一个合法子分区与一个非法分区
        ok_sub = client.post("/api/subscriptions", json={"kind": "zone", "target_id": "17"})
        assert ok_sub.status_code == 200
        assert ok_sub.json()["name"] == "单机游戏"

        bad_sub = client.post("/api/subscriptions", json={"kind": "zone", "target_id": "99999"})
        assert bad_sub.status_code == 400
