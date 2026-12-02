#!/bin/bash
# 2台構成（前方＋手首）の仕分けで、SmolVLA（train_smolvla_2cam.sh で学習）の推論・成功率の計測（1試行 = 1エピソード）
# 使い方：scripts/rollout_smolvla_2cam.sh green|yellow [回数] [チェックポイント]（既定 10回、last）
#   例：scripts/rollout_smolvla_2cam.sh yellow 3 015000
#   30000 ステップの学習のモデル：MODEL=smolvla_sort_2cam_v3_trim_30k scripts/rollout_smolvla_2cam.sh yellow 3 020000
#   動きをまとめて出す数を変えるとき：N_ACTION_STEPS=25 scripts/rollout_smolvla_2cam.sh yellow 3
#   切り替わりを滑らかにするとき：RTC=1 scripts/rollout_smolvla_2cam.sh yellow 3
#   1 コマごとの細かい上下もならすとき：RTC=1 SMOOTH=0.3 scripts/rollout_smolvla_2cam.sh yellow 3
# rollout_2cam.sh（ACT）との違い
#   - タスク文がモデルに入る。色の指定で動きが変わるので、台の上のスポンジと色を必ず合わせる
#   - temporal ensemble は使えない。50 ステップ（約1.7秒）分の動きをまとめて出し、出し切ったら次を推論する
#   - カメラ名 front/wrist を学習時と同じく camera1/camera2 に合わせる（--rename_map。無いと名前が合わずエラー）
# 録画の開始でシャッター音、終わりでチャイム（完了音）が鳴る（SOUND=0 で鳴らさない）
# リセット中にスポンジを台に戻す（お椀に入ったままだと、腕は開始姿勢のまま動かない。2026-12-02）
#   置けたら → を短く 1 回押すと、待ち時間（既定 30 秒、RESET_TIME=秒 で変更）を切り上げて次の録画を始める
#   2 回押したり押しっぱなしにしたりすると、次の録画もすぐ終わる（0 フレームだとエラーで止まる）
# 実行中は他のウィンドウで n・r・q を打たない（LeRobot のキー入力はどのウィンドウでも拾われ、→・←・Esc と同じ扱いになる）。終了は Esc
# モデルは「実行した場所」の outputs/train/<MODEL> から探す。このリポジトリのフォルダで実行する
source "$(dirname "$0")/env_2cam.sh"
case "$1" in
  green) TASK="Put the green sponge in the box" ;;
  yellow) TASK="Put the yellow sponge in the red bowl" ;;
  *) echo "usage: $0 green|yellow [回数] [チェックポイント]"; exit 1 ;;
esac
NUM_EPISODES=${2:-10}
MODEL=${MODEL:-smolvla_sort_2cam_v3_trim}
CKPT=${3:-last}
N_ACTION_STEPS=${N_ACTION_STEPS:-50}
RESET_TIME=${RESET_TIME:-30}
# RTC=1：Real-Time Chunking。次の動きのまとまりを裏で計算し、前のまとまりの終わりと滑らかにつなぐ
#   （RTC なしでは、まとまりの切り替わり（50 ステップごと）で肘・肩が数度跳び、縦にカクカクする。2026-11-16 の黄色で確認）
RTC=${RTC:-0}
INFER_ARGS=(); SUFFIX=n$N_ACTION_STEPS
if [ "$RTC" = 1 ]; then
  INFER_ARGS=(--inference.type=rtc --inference.rtc.execution_horizon=10 --inference.rtc.max_guidance_weight=10.0)
  SUFFIX=rtc
fi
# SMOOTH=0.3：関節の指令値を指数移動平均でならす（run_with_status.py。グリッパーはならさない。0 で無効）
#   RTC でも 1 コマごとの細かい上下（お手本の約 7 倍）は減らなかったため（2026-11-16）
SMOOTH=${SMOOTH:-0}
export ACTION_SMOOTH=$SMOOTH
[ "$SMOOTH" != 0 ] && SUFFIX=${SUFFIX}_s$SMOOTH
POLICY_PATH=outputs/train/$MODEL/checkpoints/$CKPT/pretrained_model
[ -d "$POLICY_PATH" ] || { echo "モデルが見つからない: $POLICY_PATH"; ls -d outputs/train/$MODEL/checkpoints/*/ 2>/dev/null; exit 1; }
command -v lerobot-rollout >/dev/null || { echo "lerobot-rollout が見つからない。先に source ~/work/robo/lerobot/.venv/bin/activate"; exit 1; }
# lerobot-rollout と同じ venv の python で、録画中／リセット中を表示するラッパー経由で実行（音声なし）
"$(dirname "$(command -v lerobot-rollout)")/python" "$(dirname "$0")/run_with_status.py" rollout \
  --play_sounds=false \
  --strategy.type=episodic \
  --policy.path=$POLICY_PATH \
  --policy.n_action_steps=$N_ACTION_STEPS "${INFER_ARGS[@]}" \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=$FOLLOWER_ID \
  --robot.max_relative_target=20 --robot.cameras="$CAMERAS" \
  --task="$TASK" \
  --dataset.repo_id=mino/rollout_${MODEL}_$1_${CKPT}_$SUFFIX --dataset.single_task="$TASK" \
  --dataset.num_episodes=$NUM_EPISODES --dataset.episode_time_s=30 --dataset.reset_time_s=$RESET_TIME \
  --dataset.push_to_hub=false --display_data=false
