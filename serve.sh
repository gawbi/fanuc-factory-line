#!/usr/bin/env bash
# 음성 에이전트용 MCP 서버를 켠다. 시뮬레이션은 ./run.sh로 먼저 켠다. 토큰은 .env에 있고, 없으면 만든다.
#   ./serve.sh              http://127.0.0.1:8000/mcp 와 /status
#   PORT=8001 ./serve.sh    다른 포트로
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q "mcp==1.30.0" uvicorn; }  # mcp 2.x는 FastMCP 이름이 바뀌어 이 서버가 뜨지 않는다
[ -f .env ] || (umask 077; echo "MCP_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" > .env)
set -a; . ./.env; set +a
exec .venv/bin/python server.py
