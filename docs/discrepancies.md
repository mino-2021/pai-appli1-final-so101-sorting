# ドキュメントとコードの食い違い

作業中に見つけた、ドキュメント（README・公式ドキュメント・コメントなど）とコードの食い違いの一覧です。
どれもコードの書き方に合わせて扱い、修正はしていません（2026-11-22 時点）。

## 学習・評価（実機）

| 場所 | ドキュメントの記述 | コードの動き |
|---|---|---|
| LeRobot `episodic.py` のコメント | バッファが空のときの保存エラーは抑える | 抑えているのは終了時の保存（202 行目）だけ。通常の保存（194 行目）は空だとエラーで止まる |
| LeRobot のキー入力のログ | 「Right arrow key pressed」 | `n` キーを押しても同じ表示になる |
| LeRobot `train.py` のコメント | 再開時はチェックポイントの設定を使う | `--steps` などコマンドで指定した値が優先される |
| `scripts/train_2cam.sh` 9 行目のコメント | 保存先は `act_sort_2cam_v3_trim` | SmolVLA・Diffusion Policy のスクリプトはそれぞれ別のフォルダーに保存する |
| LeRobot Diffusion Policy 設定の `drop_n_last_frames` | コメントの式（horizon − n_action_steps − n_obs_steps + 1）を既定値で計算すると 31 | 値は 7 |
| SmolVLA チェックポイントのカメラ名の対応 | 学習時の対応がチェックポイントに保存されている | 推論側（rollout の `context.py` 473 行目）はコマンドの `--rename_map` で上書きする。そのため評価スクリプトでも同じ対応を渡している |
| LeRobot `inference.mdx` の RTC の例 | `--strategy.type=base` の例だけ | `episodic` と組み合わせても動く（実機で確認） |
| LeRobot `inference.mdx` の RTC の説明 | 「滑らかで途切れない動き」のための機能 | 今回の記録では、1 コマごとの細かいぶれは RTC を使っても減らなかった（まとまりの切り替わりの跳びは消えた） |
| LeRobot `train.py` の再開（resume）のコメント | チェックポイントから再開する | `wandb_utils.py` は前回の W&B run に `resume="must"` で続けて記録する。チェックポイントより後に記録済みのステップは W&B が受け付けず、そのステップのグラフは学習し直した値に置き換わらない |
| LeRobot `train.py` の再開（resume）のコメント（学習率） | チェックポイントの設定から再開する（CLI の値は優先） | 学習率の下げ方の予定は保存されず、再開時に `--steps` から作り直される（保存されるのは経過ステップ数だけ）。`--steps` を増やして再開すると、cosine の学習率がほぼ 0 から途中の値（30000→50000 なら最大の約 35%）に戻る |
| LeRobot `action_queue.py` の警告 | 推論の遅れの見積もりのずれを「警告」として出す | ずれた場合も見積もり値（real_delay）をそのまま使い、動作は止まらない |
| LeRobot `robots/utils.py` の `ensure_safe_goal_position` | 型の注記は `max_relative_target: float \| dict[str, float]`（Python の約束では float と書けば int も受け付ける） | `isinstance(..., float)` で調べるので、int の `20` は `TypeError`。コマンドで `--robot.max_relative_target=20` と書くと float に変換されるので問題ない。`scripts/scripted_pick.py` では `20.0` を渡している（2026-12-06） |

## シミュレーション

| 場所 | ドキュメントの記述 | コードの動き |
|---|---|---|
| SO-ARM100 `Simulation/SO101/README.md` | グリッパーの 0〜100 の対応はまだモデルに反映されていない | `replay_sim.py`・`retarget_sim.py` では 0〜100 を関節の範囲に比例して割り当てている |
| zoo の myCobot の README | .dae の単位は読み込む側で反映すること | 実際のファイルは部品ごとに mm と m が混在。`urdf_to_mujoco.py` では書かれた単位を使ってメートルに直している |

## 対応済み・表示しない項目

- README のタイトル「スポンジ仕分けタスク」と、提出した緑だけのタスク：OK（2026-11-15）
- `scripts/rollout_2cam.sh` 3 行目の使い方（`green|white` → `green|yellow|white`）：修正済み
- `scripts/rollout_2cam.sh` 10 行目のコメント：修正済み
- `scripts/run_with_status.py` の rollout のリセット中の表示にキー操作の案内がない：「→ を短く 1 回で開始」を表示するよう修正（2026-12-02）
- `scripts/run_with_status.py` 先頭の説明が「表示を出すためのラッパー」だけ：効果音・開始姿勢・ならし・警告の非表示も書くよう修正（2026-12-02）
- `scripts/rollout_2cam.sh` のコメント「→キーも使わない」：リセット中の → は待ち時間を切り上げるだけなので、リセット中は使ってよいと修正（2026-12-02）
