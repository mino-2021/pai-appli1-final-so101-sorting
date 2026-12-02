#!/bin/bash
# 2台構成（前方＋手首）の仕分けデータ（v3_trim）で SmolVLA を追加学習
# 事前学習済みの lerobot/smolvla_base（SO-100/101 のコミュニティデータで学習）から始める
# タスク文（"Put the green sponge in the box" / "Put the yellow sponge in the red bowl"）で色を区別する
# 事前に lerobot の venv で: uv pip install -e ".[smolvla]"
# 初回は Hugging Face から smolvla_base と SmolVLM2 の設定・トークナイザーをダウンロードする
# カメラ名 front/wrist を smolvla_base の camera1/camera2 に合わせる（--rename_map）
#   名前が違うとのエラーが出たら、エラーに出た名前に直す
# GPU メモリが足りないときは BATCH=16 scripts/train_smolvla_2cam.sh
# W&B には loss などの数値だけを記録（モデルはアップロードしない）。事前に wandb login が必要
# 保存先は「実行した場所」の outputs/train/$OUT（このリポジトリのフォルダで実行する）
# ACT（train_2cam.sh）と同じく 30000 ステップ・5000 ごとに保存し、途中のチェックポイントどうしも比べられるようにする
#   学習率は cosine で、STEPS で下がりきる（途中のチェックポイントは、まだ下がりきっていない状態）
#   最初の学習（20000 ステップで下がりきる）は outputs/train/smolvla_sort_2cam_v3_trim に残している
# ステップ数・保存先を変えるとき：STEPS=... OUT=... scripts/train_smolvla_2cam.sh
BATCH=${BATCH:-24}
STEPS=${STEPS:-30000}
OUT=${OUT:-smolvla_sort_2cam_v3_trim_30k}
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=mino/so101_sort_2cam_v3_trim --batch_size=$BATCH \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=outputs/train/$OUT --job_name=$OUT \
  --wandb.enable=true --wandb.project=so101_sort --wandb.disable_artifact=true \
  --steps=$STEPS --save_freq=5000
