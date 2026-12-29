#!/usr/bin/env bash
# MCP 도구를 터미널에서 호출한다.
#   ./call.sh get_factory_status
#   ./call.sh start_fire_drill '{"robot":"B"}'
#   ./call.sh status                                   # 안경 HUD용 /status
#   URL=https://<공개 주소> ./call.sh stop_all          # 공개 URL로
set -euo pipefail
cd "$(dirname "$0")"
set -a; . ./.env; set +a
BASE=${URL:-http://127.0.0.1:${PORT:-8000}}
if [ "$1" = status ]; then
  curl -sS -w '\n[HTTP %{http_code}, %{time_total}초]\n' "$BASE/status" -H "Authorization: Bearer $MCP_TOKEN"
else
  curl -sS -w '\n[HTTP %{http_code}, %{time_total}초]\n' -X POST "$BASE/mcp" \
    -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
    -H "Authorization: Bearer $MCP_TOKEN" \
    -d "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"$1\",\"arguments\":${2:-{\}}}}"
fi
