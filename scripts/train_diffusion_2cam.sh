#!/bin/bash
# 2台構成（前方＋手首）の仕分けデータ（v3_trim）で Diffusion Policy を学習
# 追加のインストールは不要（diffusers は lerobot の venv に入っている）。事前学習済みの重みは画像エンコーダー（ResNet18）だけ
# ACT と同じくタスク文は使わず、緑・黄の区別はカメラ画像だけで行う
# 画像は 360x640 のままだと重いので 180x320 に縮め、学習時は 90% の大きさでランダムに切り抜く（ずれへの強さを付ける）
# ACT・SmolVLA と同じく 30000 ステップ・5000 ごとに保存し、同じステップどうしで比べられるようにする（学習率は cosine で下がる）
#   バッチ 32 × 30000 ＝ 96 万サンプル（データの約 54 周）。ACT・SmolVLA（24 × 30000、約 40 周）より少し多い
# ステップ数を変えるとき：STEPS=50000 scripts/train_diffusion_2cam.sh（保存先も変えるなら OUT=...）
# GPU メモリが足りないときは BATCH=16 scripts/train_diffusion_2cam.sh
# W&B には loss などの数値だけを記録（モデルはアップロードしない）。事前に wandb login が必要
# 保存先は「実行した場所」の outputs/train/$OUT（このリポジトリのフォルダで実行する）
BATCH=${BATCH:-32}
STEPS=${STEPS:-30000}
OUT=${OUT:-diffusion_sort_2cam_v3_trim}
# データの先読みを減らしてメモリ（RAM）を抑える（LeRobot の既定は 4 プロセス × 4 バッチ先読み）
#   Diffusion は 1 サンプルに直前 2 コマ × カメラ 2 台 = 4 枚の 360x640 画像を読む（縮小はモデルの中）ので、
#   既定のままだと開始直後に RAM（31GB）が足りなくなり、PC が固まった（2026-12-02）
NUM_WORKERS=${NUM_WORKERS:-2}
PREFETCH=${PREFETCH:-2}
lerobot-train \
  --dataset.repo_id=mino/so101_sort_2cam_v3_trim --batch_size=$BATCH \
  --num_workers=$NUM_WORKERS --prefetch_factor=$PREFETCH \
  --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
  --policy.resize_shape='[180,320]' --policy.crop_ratio=0.9 \
  --output_dir=outputs/train/$OUT --job_name=$OUT \
  --wandb.enable=true --wandb.project=so101_sort --wandb.disable_artifact=true \
  --steps=$STEPS --save_freq=5000
