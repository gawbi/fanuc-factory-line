"""공장 MCP 서버. 음성 에이전트의 고수준 명령(도구 5개)을 시뮬레이션의 제어 창구(control.py)로 옮긴다.

    MCP (streamable HTTP, /mcp)  ->  http://127.0.0.1:8770 (sim.py 안의 control.py)  ->  로봇 팔, 벨트, AMR, 화재
    GET /status                  ->  안경 HUD용 JSON

실행: ./serve.sh   (시뮬레이션은 ./run.sh로 먼저 켠다. 토큰은 .env의 MCP_TOKEN)
~/로키드안경/server.py 와 같은 틀이다. 거기서는 ROS 2로 로봇에 닿았고, 여기서는 HTTP로 닿는다.
"""

import asyncio
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.request
from typing import Literal

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

Robot = Literal["A", "B", "C", "AMR"]

SIM = os.environ.get("SIM_URL", "http://127.0.0.1:8770")
LONG_POLL_S = 25.0  # /status?since= 가 변화를 기다리는 최대 시간
NO_SIM = "시뮬레이션과 연결되지 않았습니다."
NAMES = {"A": "CNC 앞 로봇", "B": "용접 셀", "C": "빈피킹 로봇", "AMR": "운반 로봇"}
FIRE_SENTENCES = {
    "dispatched": "{}에 화재가 발생해 소방 로봇이 출동했습니다.",
    "spraying": "소방 로봇이 {}의 불을 끄고 있습니다.",
    "returning": "{}의 불을 껐고 소방 로봇이 복귀하고 있습니다.",
}
CNC_SENTENCES = {
    "idle": "CNC는 로봇이 소재를 넣고 빼는 중입니다.",
    "cutting": "CNC는 가공 중입니다.",
    "done": "CNC는 가공을 마쳤습니다.",
    "hold": "CNC는 가공 중에 문이 열려 멈췄습니다.",
}
AMR_SENTENCES = {
    "docked": "상자에는 {}개가 담겨 있습니다.",
    "to_ship": "운반 로봇이 상자를 싣고 출하 스테이션으로 가고 있습니다.",
    "unloading": "운반 로봇이 출하 스테이션에서 상자를 비우고 있습니다.",
    "to_dock": "운반 로봇이 빈 상자를 싣고 돌아오고 있습니다.",
}


GLASS_ALERT = 0.8  # 보호 유리의 오염도가 이만큼이면 교체를 알린다(torch_eye.GLASS_ALERT와 같다. 이 서버는 시뮬레이션 코드를 임포트하지 않는다)


def fetch() -> dict | None:
    """시뮬레이션의 지금 상태. 닿지 않으면 None."""
    try:
        with urllib.request.urlopen(SIM + "/state", timeout=1.0) as response:
            return json.load(response) or None  # 시뮬레이션이 막 떠서 아직 비어 있으면 연결 안 된 것으로 본다
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def send(name: str, **arguments) -> bool:
    """명령 하나를 시뮬레이션에 넣는다. 실행됐으면 True(그 뒤의 fetch()는 실행된 뒤의 상태를 본다)."""
    request = urllib.request.Request(
        SIM + "/command", data=json.dumps({"name": name, **arguments}).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=3.0) as response:  # 시뮬레이션이 다음 프레임에 실행할 때까지 기다린다
            return bool(json.load(response).get("applied"))
    except (urllib.error.URLError, TimeoutError, ValueError):
        return False


def burning(state: dict) -> dict | None:
    """진행 중인 화재 {"target", "phase"}. 없으면 None."""
    fire = state.get("fire")
    return fire if fire and fire["target"] in NAMES and fire["phase"] in FIRE_SENTENCES else None


def fire_sentence(fire: dict) -> str:
    return FIRE_SENTENCES[fire["phase"]].format(NAMES[fire["target"]])


def compose_status(state: dict | None) -> str:
    """get_factory_status가 음성으로 읽어 줄 한국어 문장들을 만든다.

    state는 control.py의 publish()가 내는 사전이다. 연결이 끊겼으면 None.
    규칙: 좌표와 JSON을 넣지 않는다. 귀로 한 번 듣고 이해되는 길이로. 급한 것(화재, 정지)을 먼저 말한다.
    """
    if state is None:
        return NO_SIM
    # TODO(human): 아래는 동작만 하는 기본 문장이다. 현장에서 듣고 싶은 순서와 말투로 다듬는다.
    #   예: 숫자를 다 읽을지("가공 5개, 용접 5개, 출하 3개") 막힌 곳만 말할지, 정상일 때는 한 문장으로 줄일지.
    parts = []
    fire = burning(state)
    if fire:
        parts.append(fire_sentence(fire))
    if state["stopped"]:
        parts.append("정지 명령으로 라인이 멈춰 있습니다.")
    if state["faults"]:
        parts.append(f"로봇 프로그램 {len(state['faults'])}개가 문제가 생겨 멈췄습니다.")
    if state["weld"].get("glass", 0.0) >= GLASS_ALERT:
        parts.append(f"용접 카메라의 보호 유리를 바꿀 때가 됐습니다. 오염도 {round(state['weld']['glass'] * 100)}퍼센트입니다.")
    parts.append(CNC_SENTENCES.get(state["cnc"]["status"], "CNC 상태를 알 수 없습니다."))
    parts.append(AMR_SENTENCES.get(state["ship"]["amr"], "운반 로봇 상태를 알 수 없습니다.").format(state["ship"]["count"]))
    parts.append(f"지금까지 가공 {state['cnc']['cycles']}개, 용접 {state['weld']['welds']}개, 출하 {state['ship']['shipped']}개입니다.")
    if state["weld"].get("rejects"):
        parts.append(f"용접 불량은 {state['weld']['rejects']}개를 걸러 냈습니다.")
    return " ".join(parts)


def status_fields(state: dict | None) -> dict:
    """안경 HUD용 상태. 시각(t)은 넣지 않으므로 version은 상태가 바뀔 때만 바뀐다."""
    fire = burning(state) if state else None
    fields = {
        "connected": state is not None,
        "fire": {"robot": fire["target"], "name": NAMES[fire["target"]], "phase": fire["phase"]} if fire else None,
        "stopped": bool(state and state["stopped"]),
        "cnc": state["cnc"]["status"] if state else None,
        "machined": state["cnc"]["cycles"] if state else None,
        "welded": state["weld"]["welds"] if state else None,
        "rejected": state["weld"].get("rejects", 0) if state else None,  # 용접 검사에서 떨어져 불량 상자로 간 제품
        "glass_percent": round(state["weld"].get("glass", 0.0) * 100) if state else None,  # 용접 카메라 보호 유리의 오염도
        "amr": state["ship"]["amr"] if state else None,
        "tote_count": state["ship"]["count"] if state else None,
        "tote_kg": state["ship"]["kg"] if state else None,
        "shipped": state["ship"]["shipped"] if state else None,
        "faults": state["faults"] if state else [],
        "summary": compose_status(state),
    }
    fields["version"] = hashlib.sha1(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:8]
    return fields


# 터널 뒤에서는 Host 헤더가 공개 주소로 오므로 허용 목록에 없으면 SDK가 421로 거부한다.
PUBLIC_HOST = os.environ.get("PUBLIC_HOST", "")
mcp = FastMCP(
    "factory",
    stateless_http=True,  # initialize 없이 요청 하나로 끝난다
    json_response=True,  # SSE 대신 JSON 한 덩어리
    transport_security=TransportSecuritySettings(
        allowed_hosts=["127.0.0.1:*", "localhost:*"] + ([PUBLIC_HOST, PUBLIC_HOST + ":*"] if PUBLIC_HOST else [])
    ),
)


def answer(text: str, state: dict | None) -> str:
    """불이 난 동안에는 도구 응답 끝에 화재 문장을 붙인다. 상황을 묻지 않아도 에이전트가 화재를 알게 된다."""
    fire = burning(state) if state else None
    return f"{text} {fire_sentence(fire)}" if fire else text


# structured_output=False: 음성용 문장만 내보낸다(SDK가 붙이는 {"result": ...} 래퍼 없음).
@mcp.tool(structured_output=False)
def get_factory_status() -> str:
    """공장 현황을 한국어로 알려 준다: 화재와 소방 로봇의 진행, 정지 여부, CNC 상태, 상자와 운반 로봇, 지금까지의 가공·용접·출하 수."""
    return compose_status(fetch())


@mcp.tool(structured_output=False)
def stop_all() -> str:
    """라인을 즉시 세운다(로봇 팔 넷, 벨트, 운반 로봇). 쥐고 있던 소재는 쥔 채로 선다. 불을 끄는 소방 로봇은 세우지 않는다. 언제든 부를 수 있다."""
    state = fetch()
    if state is None or not send("stop"):
        return NO_SIM
    return answer("라인을 정지시켰습니다.", state)


@mcp.tool(structured_output=False)
def resume_all() -> str:
    """stop_all로 세운 라인을 다시 돌린다. 로봇들은 멈췄던 자리에서 하던 동작을 이어서 한다."""
    state = fetch()
    if state is None:
        return NO_SIM
    if not state["stopped"]:
        return answer("라인은 이미 돌고 있습니다.", state)
    return answer("라인을 다시 돌립니다.", state) if send("resume") else NO_SIM


@mcp.tool(structured_output=False)
def send_amr() -> str:
    """상자가 다 차지 않았어도 운반 로봇을 지금 출하 스테이션으로 보낸다. 접수만 하고 바로 돌아온다."""
    state = fetch()
    if state is None:
        return NO_SIM
    fire = burning(state)
    if fire and fire["target"] == "AMR" and fire["phase"] != "returning":
        return "운반 로봇에 불이 나 있어 지금은 움직일 수 없습니다."
    if state["stopped"]:
        return answer("라인이 정지돼 있습니다. 먼저 다시 돌려야 합니다.", state)
    if state["ship"]["amr"] != "docked":
        return answer("운반 로봇은 이미 이동 중입니다.", state)
    if state["ship"]["count"] == 0:
        return answer("상자가 비어 있어 보낼 것이 없습니다.", state)
    return answer(f"운반 로봇을 보냈습니다. 상자에 {state['ship']['count']}개가 있습니다.", state) if send("ship") else NO_SIM


@mcp.tool(structured_output=False)
def replace_glass() -> str:
    """용접 토치 옆 카메라의 보호 유리를 새것으로 바꿨다고 기록한다. 오염도가 0으로 돌아간다. 사람이 실제로 유리를 바꾼 뒤에 부른다."""
    state = fetch()
    if state is None:
        return NO_SIM
    before = round(state["weld"].get("glass", 0.0) * 100)
    return f"보호 유리 교체를 기록했습니다. 오염도가 {before}퍼센트에서 0으로 돌아갔습니다." if send("glass") else NO_SIM


@mcp.tool(structured_output=False)
def start_fire_drill(robot: Robot) -> str:
    """화재 훈련: 로봇 하나에 불을 낸다. A는 CNC 앞 로봇, B는 용접 셀, C는 빈피킹 로봇, AMR은 운반 로봇. 그 로봇이 멈추고 소방 로봇이 출동해 끈다."""
    state = fetch()
    if state is None:
        return NO_SIM
    if not state["fire_enabled"]:
        return "화재 기능이 꺼진 채로 시뮬레이션이 떠 있습니다."
    if state["fire"]["target"]:  # 복귀 중에도 다음 불은 낼 수 없다(불은 한 번에 하나)
        return answer("소방 로봇이 아직 출동 중이라 새 훈련을 시작할 수 없습니다.", state)
    return f"{NAMES[robot]}에 화재 훈련을 시작했습니다. 소방 로봇이 출동합니다." if send("fire", target=robot) else NO_SIM


@mcp.custom_route("/status", methods=["GET"])
async def status(request):
    """안경 HUD용 읽기 전용 상태(JSON). ?since=<version>을 주면 상태가 바뀌거나 25초가 지날 때까지 기다렸다가 답한다."""
    since = request.query_params.get("since")
    snap, deadline = status_fields(await asyncio.to_thread(fetch)), time.monotonic() + LONG_POLL_S
    while snap["version"] == since and time.monotonic() < deadline:
        await asyncio.sleep(0.3)
        snap = status_fields(await asyncio.to_thread(fetch))
    return JSONResponse(snap)


def require_token(app, token: bytes):
    """Authorization: Bearer <token> 이 아닌 HTTP 요청은 401로 돌려보낸다."""

    async def guarded(scope, receive, send):
        if scope["type"] == "http" and not hmac.compare_digest(dict(scope["headers"]).get(b"authorization", b""), b"Bearer " + token):
            await send({"type": "http.response.start", "status": 401, "headers": [(b"content-type", b"text/plain")]})
            await send({"type": "http.response.body", "body": b"unauthorized"})
            return
        await app(scope, receive, send)  # lifespan 이벤트는 그대로 통과시켜야 SDK가 뜬다

    return guarded


def main():
    token = os.environ.get("MCP_TOKEN", "").encode()
    assert token, "MCP_TOKEN이 비어 있습니다. 토큰 없이 로봇 제어를 공개하지 않습니다."
    # CORS를 토큰 검사 바깥에 둔다. 브라우저의 사전 요청(OPTIONS)에는 토큰이 실리지 않기 때문이다.
    app = CORSMiddleware(
        require_token(mcp.streamable_http_app(), token),
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "ngrok-skip-browser-warning"],
    )
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
