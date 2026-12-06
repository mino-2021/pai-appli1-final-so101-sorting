#!/bin/bash
# 学習したモデルを使わずに、実機で仕分けをする（scripted_pick.py）。ポート・ID・前方カメラは env_2cam.sh の値を使う
# 使い方：
#   scripts/scripted_pick.sh --no-robot              ロボットにつながず、カメラだけで「見つける・計画」まで
#   scripts/scripted_pick.sh                         実機で動かす（色は自動、1 回ごとに Enter で実行）
#   scripts/scripted_pick.sh --color yellow --slow 2 黄色だけ、2 倍の時間をかけて動かす（既定 1.5 倍）
#   scripts/scripted_pick.sh --pan-yellow -8         お椀の上で放す pan をお手本から −8 度（既定 −5。緑は --pan-green、既定 0）
# 台にはスポンジを 1 個だけ置く。止めるときは Ctrl+C（その場で止まって開始の姿勢へ戻る）
# 計画のたびに、見つけた位置の画像と動き（.npz）を outputs/scripted_pick/ に保存する。このリポジトリのフォルダで実行する
source "$(dirname "$0")/env_2cam.sh"
command -v lerobot-rollout >/dev/null || { echo "先に source ~/work/robo/lerobot/.venv/bin/activate"; exit 1; }
# CAMERAS の front の index_or_path を取り出す
FRONT=$(echo "$CAMERAS" | grep -o 'front: {[^}]*}' | grep -o 'index_or_path: [^,]*' | cut -d' ' -f2)
"$(dirname "$(command -v lerobot-rollout)")/python" "$(dirname "$0")/scripted_pick.py" \
  --port "$FOLLOWER_PORT" --id "$FOLLOWER_ID" --front "$FRONT" "$@"
