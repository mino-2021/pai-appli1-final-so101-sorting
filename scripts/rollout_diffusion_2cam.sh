#!/bin/bash
# 2台構成（前方＋手首）の仕分けで、Diffusion Policy（train_diffusion_2cam.sh で学習）の推論・成功率の計測（1試行 = 1エピソード）
# 使い方：scripts/rollout_diffusion_2cam.sh green|yellow [回数] [チェックポイント]（既定 10回、last）
#   例：scripts/rollout_diffusion_2cam.sh yellow 3 030000
#   動きをまとめて出す数を変えるとき：N_ACTION_STEPS=16 scripts/rollout_diffusion_2cam.sh yellow 3（既定は学習時の 32）
#   ノイズを取り除く回数：既定 10（N_INFER=100 で学習時と同じ回数）
#     1 回の推論が 100 回だと約 0.78 秒、10 回だと約 0.08 秒（RTX A5000、2026-12-03）。推論中は腕が止まるので 10 にする
#     学習データでの予測の誤差は 100 回 0.59 度、10 回 0.64 度でほぼ同じ（DDIM 10 回は 0.71 度）
#   関節の指令値のならし：既定 0.3（SmolVLA の評価と同じ条件）。ならさないときは SMOOTH=0
# rollout_2cam.sh（ACT）・rollout_smolvla_2cam.sh との違い
#   - ACT と同じくタスク文は使わない。色の区別は画像だけ（色の指定はデータのラベルとデータセット名にだけ入る）
#   - temporal ensemble は使えない。32 ステップ（約1.1秒）分の動きをまとめて出し、出し切ったら次を推論する
#   - RTC は使えない（SmolVLA などフローマッチングのモデル用）
#   - カメラ名は front/wrist のまま学習しているので --rename_map は付けない
# 録画の開始でシャッター音、終わりでチャイム（完了音）が鳴る（SOUND=0 で鳴らさない）
# リセット中にスポンジを台に戻す（入れ物に入ったままだと、腕は開始姿勢のまま動かない）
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
MODEL=${MODEL:-diffusion_sort_2cam_v3_trim}
CKPT=${3:-last}
N_ACTION_STEPS=${N_ACTION_STEPS:-32}
RESET_TIME=${RESET_TIME:-30}
N_INFER=${N_INFER:-10}
INFER_ARGS=(--policy.num_inference_steps=$N_INFER)
SUFFIX=n${N_ACTION_STEPS}_i$N_INFER
# SMOOTH=0.3：関節の指令値を指数移動平均でならす（run_with_status.py。グリッパーはならさない。0 で無効）
SMOOTH=${SMOOTH:-0.3}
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
  --robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=$FOLLOWER_ID \
  --robot.max_relative_target=20 --robot.cameras="$CAMERAS" \
  --task="$TASK" \
  --dataset.repo_id=mino/rollout_${MODEL}_$1_${CKPT}_$SUFFIX --dataset.single_task="$TASK" \
  --dataset.num_episodes=$NUM_EPISODES --dataset.episode_time_s=30 --dataset.reset_time_s=$RESET_TIME \
  --dataset.push_to_hub=false --display_data=false
