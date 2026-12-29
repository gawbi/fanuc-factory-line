#!/usr/bin/env bash
# 공장 씬을 켠다. Ctrl-C 한 번(또는 Isaac Sim 창 닫기)으로 끈다. 인자는 sim.py로 넘어간다.
#   ./run.sh                  전체가 보이는 카메라로
#   ./run.sh --view cnc       CNC 셀 가까이로 (weld, ship, all)
#   ./run.sh --no-warehouse   창고 배경 없이 (빨리 뜬다)
#   QUIET=1 ./run.sh          전원 프로파일을 올리지 않는다(팬 소리가 작다)
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs

# FANUC URDF에 그리퍼를 단 USD. 한 번만 만들면 된다(약 40초).
for robot in crx20ia_l crx10ia_l m10_12_14d; do
  if [ ! -d "assets/$robot" ]; then
    echo "에셋을 만듭니다 (처음 한 번, 약 40초)"
    ~/isaacsim62_env/bin/python build_assets.py >logs/build.log 2>&1 || { echo "실패했습니다. logs/build.log 를 확인하세요."; exit 1; }
    break
  fi
done

# balanced 프로파일에서 CPU 클럭이 700MHz에 묶여 10fps가 된 적이 있다(실측). 켜 둔 동안만 performance로 올린다.
# 다만 performance는 팬을 최대로 돌린다. 전원을 꽂고 잰 날에는 balanced에서도 묶이지 않고 속도가 같았다: 그럴 때는 QUIET=1.
PROFILE=
[ -z "$QUIET" ] && PROFILE=$(powerprofilesctl get 2>/dev/null || true)
[ -n "$PROFILE" ] && powerprofilesctl set performance
# 파지 서버(GraspGenX). 준비돼 있으면 같이 켜고 같이 끈다. 없으면 로봇 C는 카메라로 추정한 자세에 규칙을 적용해 집고
# (서버가 있으면 그 자세로 놓은 모양 전체를 서버에 다시 묻는 것이 규칙보다 먼저다),
# --no-eye면 시뮬레이터에서 읽은 자세에 규칙을 적용한다(README의 "빈피킹의 눈").
GRASP=~/graspgen/GraspGenX/.venv/bin/python
GRASP_PID=
if [[ " $* " != *" --no-eye "* ]] && [ -x "$GRASP" ] && ! pgrep -f "grasp_server[.]py" >/dev/null; then
  "$GRASP" grasp_server.py >logs/grasp_server.log 2>&1 &
  GRASP_PID=$!
fi
restore() {
  [ -n "$PROFILE" ] && powerprofilesctl set "$PROFILE"
  [ -n "$GRASP_PID" ] && kill "$GRASP_PID" 2>/dev/null
  true
}
trap restore EXIT
trap 'exit 130' INT TERM # 신호로 끝날 때도 EXIT 트랩이 돌아 프로파일을 되돌린다

~/isaacsim62_env/bin/python sim.py "$@" 2>&1 | tee logs/sim.log | grep --line-buffered -E '^\[ *[0-9.]+s\] \[(CNC|용접|출하|화재|SIM)\]|^\[SIM\]|경고|기구학 확인|Traceback|^  File|Error:'
