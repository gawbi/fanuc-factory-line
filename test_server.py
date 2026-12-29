"""server.py의 문장과 HUD 상태를 시뮬레이션 없이 확인한다.  실행: .venv/bin/python test_server.py"""

import server

BASE = {
    "t": 12.0, "stopped": False, "fire_enabled": True, "faults": [],
    "cnc": {"status": "cutting", "cycles": 2, "task": "가공 중"},
    "weld": {"welds": 1, "task": "소재를 기다린다", "glass": 0.12, "shutter_closed": True},
    "ship": {"amr": "docked", "count": 2, "kg": 4.7, "shipped": 0, "trips": 0},
    "fire": {"target": None, "phase": None, "put_out": 0},
}  # fmt: skip


def variant(**changes):
    return {**BASE, **changes}


def test_disconnected():
    assert server.compose_status(None) == server.NO_SIM
    assert server.status_fields(None)["connected"] is False


def test_fire_comes_first():
    text = server.compose_status(variant(fire={"target": "B", "phase": "spraying", "put_out": 0}))
    assert text.startswith("소방 로봇이 용접 셀의 불을 끄고 있습니다."), text


def test_glass_alert():
    assert "보호 유리" not in server.compose_status(BASE) and server.status_fields(BASE)["glass_percent"] == 12
    dirty = variant(weld={**BASE["weld"], "glass": 0.83})
    assert "보호 유리를 바꿀 때" in server.compose_status(dirty) and "83퍼센트" in server.compose_status(dirty)


def test_rejects_are_mentioned():
    assert "불량" not in server.compose_status(BASE) and server.status_fields(BASE)["rejected"] == 0
    flawed = variant(weld={**BASE["weld"], "rejects": 2})
    assert "불량은 2개" in server.compose_status(flawed) and server.status_fields(flawed)["rejected"] == 2


def test_no_fire_sentence_without_fire():
    assert "화재" not in server.compose_status(BASE) and "소방" not in server.compose_status(BASE)
    assert server.status_fields(BASE)["fire"] is None


def test_stop_is_mentioned():
    assert "멈춰" in server.compose_status(variant(stopped=True))


def test_version_ignores_time_but_follows_state():
    same = server.status_fields(variant(t=99.0))["version"]
    assert same == server.status_fields(BASE)["version"]
    assert same != server.status_fields(variant(stopped=True))["version"]


def test_tools_without_simulation(monkeypatch=None):
    server.fetch = lambda: None  # 시뮬레이션이 꺼져 있을 때
    for tool in (server.stop_all, server.resume_all, server.send_amr):
        assert tool() == server.NO_SIM
    assert server.start_fire_drill("A") == server.NO_SIM


def test_send_amr_refusals():
    sent = []
    server.send = lambda name, **kw: sent.append(name) or True
    server.fetch = lambda: variant(ship={**BASE["ship"], "count": 0})
    assert "비어" in server.send_amr() and not sent
    server.fetch = lambda: variant(ship={**BASE["ship"], "amr": "to_ship"})
    assert "이미 이동" in server.send_amr() and not sent
    server.fetch = lambda: BASE
    assert "보냈습니다" in server.send_amr() and sent == ["ship"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("통과:", name)
