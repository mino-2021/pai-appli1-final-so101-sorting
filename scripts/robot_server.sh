#!/bin/bash
# LLM（Claude Code の Fable など）から SO-101 を動かすためのサーバー（robot_server.py）。ポート・ID・カメラは env_2cam.sh の値を使う
# 使い方（このリポジトリのフォルダで、別の端末で起動したままにする）：
#   scripts/robot_server.sh               実機につないで、命令を待つ
#   scripts/robot_server.sh --no-robot    ロボットにつながず、カメラだけ（動きは計算だけ。終わるとシミュレーション用に保存）
#   scripts/robot_server.sh --slow 2      動きを 2 倍の時間で（既定 1.5 倍）
# 命令は python3 scripts/robot_cli.py look などで送る（docs/llm_robot.md）。止めるときはこの端末で Ctrl+C
source "$(dirname "$0")/env_2cam.sh"
command -v lerobot-rollout >/dev/null || { echo "先に source ~/work/robo/lerobot/.venv/bin/activate"; exit 1; }
# CAMERAS の front・wrist の index_or_path を取り出す
cam() { echo "$CAMERAS" | grep -o "$1: {[^}]*}" | grep -o 'index_or_path: [^,]*' | cut -d' ' -f2; }
"$(dirname "$(command -v lerobot-rollout)")/python" "$(dirname "$0")/robot_server.py" \
  --port "$FOLLOWER_PORT" --id "$FOLLOWER_ID" --front "$(cam front)" --wrist "$(cam wrist)" "$@"
