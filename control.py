"""시뮬레이션 안의 작은 HTTP 창구. server.py(음성 에이전트용 MCP 서버)가 여기서 상태를 읽고 명령을 넣는다.

    GET  /state     지금 상태(JSON). sim.py가 프레임마다 갱신한다
    POST /command   {"name": "stop"} 같은 명령. 줄에 쌓였다가 다음 프레임에 실행되고, 실행된 뒤에 응답한다
                    stop(전부 정지) | resume(다시) | ship(AMR을 지금 보낸다) | fire + target(A, B, C, AMR)

127.0.0.1에만 연다. 바깥에서 오는 요청의 토큰 검사는 server.py가 한다.
"""

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Control:
    def __init__(self, port):
        self.state, self.commands, self.stopped = {}, queue.Queue(), False
        control = self

        class Handler(BaseHTTPRequestHandler):
            def reply(self, code, body):
                data = json.dumps(body, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.reply(200, control.state) if self.path == "/state" else self.reply(404, {"error": "not found"})

            def do_POST(self):
                try:
                    command = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    assert self.path == "/command" and isinstance(command, dict) and isinstance(command.get("name"), str)
                except (ValueError, AssertionError):
                    return self.reply(400, {"error": "POST /command 에 {\"name\": ...} 을 보낸다"})
                # 실행되어 상태에 반영될 때까지 기다렸다가 답한다. 바로 답하면 곧이어 온 요청이 묵은 상태를 보고 판단한다
                # (정지 직후의 재개가 "이미 돌고 있다"며 무시됐다).
                command["done"] = threading.Event()
                control.commands.put(command)
                self.reply(202, {"applied": command["done"].wait(2.0)})

            def log_message(self, *args):  # 요청마다 터미널에 찍지 않는다
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def step(self, s, t):
        """프레임마다 한 번, 시뮬레이션 스레드에서: 쌓인 명령을 실행하고 상태를 갈아 끼운 뒤, 기다리던 요청을 깨운다."""
        done = []
        while not self.commands.empty():
            command = self.commands.get_nowait()
            done.append(command["done"])
            name = command["name"]
            if name in ("stop", "resume"):
                self.stopped = name == "stop"
                (s.line.halted.add if self.stopped else s.line.halted.discard)("stop")
                for arm in s.arms:
                    arm.pause(self.stopped, "stop")
                (s.ship.amr.halted.add if self.stopped else s.ship.amr.halted.discard)("stop")  # Spot은 세우지 않는다(불을 끄던 중일 수 있다)
            elif name == "ship":
                s.ship.dispatch = True
            elif name == "fire" and s.fire:
                s.fire.ignite(command.get("target"))
            elif name == "glass":
                s.weld.replace_glass()

        fire = s.fire  # 상태는 한 번에 갈아 끼운다(요청 스레드는 통째로 읽는다)
        self.state = {
            "t": round(t, 1),
            "stopped": self.stopped,
            "cnc": {"status": s.cnc.machine.status, "cycles": s.cnc.machine.cycles, "task": s.cnc.task},
            "weld": {"welds": s.weld.welds, "rejects": s.weld.rejects, "task": s.weld.task, "glass": round(s.weld.eye.glass, 3), "shutter_closed": s.weld.eye.closed},
            "ship": {"amr": s.ship.state, "count": round(s.ship.weight / s.part_mass), "kg": round(s.ship.weight, 1), "shipped": s.ship.shipped, "trips": s.ship.trips},
            "fire": None if fire is None else {"target": fire.target, "phase": fire.phase, "put_out": fire.put_out},
            "fire_enabled": fire is not None,
            "faults": [fault for cell in (s.cnc, s.weld, s.ship) for fault in cell.faults],
        }
        for event in done:
            event.set()
