"""lerobot-record / lerobot-rollout を、録画中／リセット中がターミナルで分かる表示付きで実行する。

使い方：python run_with_status.py record|rollout <lerobot-record / lerobot-rollout と同じ引数>

LeRobot 本体は変更せず、状態の切り替わりで呼ばれる log_say を差し替えて
色付きの表示と残り時間を出す（LeRobot の読み上げ音声は出さない）。
rollout では、さらに次のことをする。
  - 録画の開始（シャッター音）と終了（チャイムの完了音）で効果音を鳴らす（SOUND=0 で無効）
  - 起動時にお手本の開始姿勢へ動かす（REST_POSE=0 で無効）
  - 関節の指令値をならす（ACTION_SMOOTH=0.3 など。既定は無効）
  - RTC の推論の遅れの警告を出さない
録画中・リセット中とも、ログを出す前に残り時間の行を消す。
"""

import os
import shutil
import subprocess
import sys
import threading
import time

MODE = sys.argv.pop(1) if len(sys.argv) > 1 else ""
if MODE == "record":
    import lerobot.scripts.lerobot_record as entry

    patched = [entry]
    RUN_HINT = "  （終わったら n）"
    RESET_HINT = "  （準備できたら n で次の録画）"
elif MODE == "rollout":
    import lerobot.rollout.strategies.episodic as episodic
    import lerobot.scripts.lerobot_rollout as entry

    patched = [episodic]
    RUN_HINT = "  （AIで自動動作中、キーは押さない）"
    # リセット中の → は、待ち時間を切り上げて次の録画を始めるだけ（LeRobot の episodic.py の _reset_loop）
    RESET_HINT = "  （スポンジを台の次の位置に置く。置けたら → を短く1回で開始）"
else:
    sys.exit("usage: run_with_status.py record|rollout [args...]")

RED = "\033[1;97;41m"
YELLOW = "\033[1;30;43m"
CYAN = "\033[1;30;46m"
RESET = "\033[0m"


def arg_value(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return float(a.split("=", 1)[1])
    return default


EPISODE_S = arg_value("dataset.episode_time_s", 60)
RESET_S = arg_value("dataset.reset_time_s", 60)
NUM_EPISODES = int(arg_value("dataset.num_episodes", 50))

state = {"label": None, "color": "", "start": 0.0, "limit": 0.0, "count": 0}


def show(label, color, limit, note=""):
    state.update(label=label, color=color, start=time.time(), limit=limit)
    sys.stdout.write(f"\033]0;{label}\007")  # ウィンドウのタイトルにも表示
    sys.stdout.write(f"\n{color}{'':>4}{label}{note}{'':>4}{RESET}\n")
    sys.stdout.flush()


def ticker():
    while True:
        time.sleep(0.5)
        if state["limit"]:
            left = max(0, state["limit"] - (time.time() - state["start"]))
            sys.stdout.write(f"\r\033[K{state['color']} {state['label']} 残り {left:4.0f}秒 {RESET}")
            sys.stdout.flush()


SOUND_DIR = "/usr/share/sounds/freedesktop/stereo"
SOUND_ON = MODE == "rollout" and os.environ.get("SOUND", "1") != "0"


def play(name):
    """効果音を鳴らす（待たない）。pw-play か音のファイルが無いときは端末のベルにする。"""
    if not SOUND_ON:
        return
    path = f"{SOUND_DIR}/{name}.oga"
    if shutil.which("pw-play") and os.path.exists(path):
        subprocess.Popen(["pw-play", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        sys.stdout.write("\a")
        sys.stdout.flush()


def log_say(text, play_sounds=True, blocking=False):
    if text.startswith("Recording episode"):
        state["count"] += 1
        play("camera-shutter")  # bell.oga は 0.14 秒で聞こえにくい
        show(f"● 録画中 {state['count']}/{NUM_EPISODES}", RED, EPISODE_S, RUN_HINT)
    elif text == "Reset the environment":
        play("complete")
        show("■ リセット中", YELLOW, RESET_S, RESET_HINT)
    elif text == "Re-record episode":
        state["count"] -= 1
        show("↺ 撮り直し", CYAN, 0)
    elif text == "Stop recording":
        play("complete")
        show("■ 収録終了（保存中、閉じずに待つ）", CYAN, 0)
    else:
        show(text, CYAN, 0)


def install_action_smoothing(alpha):
    """推論した関節の指令値を指数移動平均でならしてからロボットへ送る（グリッパーはならさない）。

    SmolVLA は、1 コマごとの指令がお手本より細かく上下する（2 階差分でお手本の約 7 倍、2026-11-16）。
    alpha は新しい値の重み（小さいほど滑らかだが遅れる。0.3 で遅れは約 3 コマ = 0.1 秒）。
    LeRobot の ActionInterpolator.add を差し替えるので、保存される action もならした後の値になる。
    """
    import time as _time

    from lerobot.utils.action_interpolator import ActionInterpolator

    orig_add, orig_reset = ActionInterpolator.add, ActionInterpolator.reset
    ema = {"y": None, "t": 0.0}

    def add(self, action):
        now = _time.perf_counter()
        if ema["y"] is None or now - ema["t"] > 0.5:  # エピソードの始め（間が空いた）ではならさない
            ema["y"] = action.clone()
        else:
            y = ema["y"] + alpha * (action - ema["y"])
            y[-1] = action[-1]  # 最後の要素（グリッパー）はそのまま
            ema["y"] = y
        ema["t"] = now
        orig_add(self, ema["y"].clone())

    def reset(self):
        ema["y"] = None
        orig_reset(self)

    ActionInterpolator.add, ActionInterpolator.reset = add, reset
    print(f"関節の指令値をならす（alpha={alpha}、グリッパー以外）")


def keep_status_line_clean():
    """ログを出す前に、残り時間の行を消す（ログの後ろに「● 録画中」が何度も残らないように）。

    残り時間の行は ticker が 0.5 秒ごとに描き直すので、ログの下にまた出る。
    """
    import logging

    orig_emit = logging.StreamHandler.emit

    def emit(self, record):
        if state["limit"]:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
        orig_emit(self, record)

    logging.StreamHandler.emit = emit


keep_status_line_clean()

# お手本（so101_sort_2cam_v3_trim の全 40 エピソード）の開始姿勢の平均（度、グリッパーは 0〜100）
REST_POSE = {
    "shoulder_pan.pos": -0.7,
    "shoulder_lift.pos": -101.9,
    "elbow_flex.pos": 94.1,
    "wrist_flex.pos": 71.7,
    "wrist_roll.pos": -1.1,
    "gripper.pos": 0.8,
}


def install_rest_pose():
    """起動時に、お手本の開始姿勢へ動かし、リセット・終了時の戻り先もその姿勢にする。

    LeRobot は起動した瞬間の姿勢を「初期姿勢」として覚え、リセットのたびにそこへ戻す。
    前の実行がカメラ切断などで途中で止まると、腕が変な姿勢のまま次の実行が始まり、
    毎回そこへ戻ってしまう（2026-11-19：pan −95・肩 −5 から全エピソードが始まった）。
    """
    import lerobot.rollout.strategies.episodic as episodic_mod

    cls = episodic_mod.EpisodicStrategy
    orig_setup = cls.setup

    def setup(self, ctx):
        hw = ctx.hardware
        before = hw.initial_position or {}
        far = {k: round(before[k] - v) for k, v in REST_POSE.items() if k in before and abs(before[k] - v) > 10}
        if far:
            print(f"起動時の姿勢がお手本の開始姿勢と違う（差：{far}）。3 秒かけて開始姿勢へ動かす")
        hw.initial_position = dict(REST_POSE)
        cls._return_to_initial_position(hw, duration_s=3)
        orig_setup(self, ctx)

    cls.setup = setup


if MODE == "rollout":
    import logging

    # REST_POSE=0 で無効（起動時の姿勢をそのまま初期姿勢にする、LeRobot の元の動き）
    if os.environ.get("REST_POSE", "1") != "0":
        install_rest_pose()

    # RTC の「Indexes diff is not equal to real delay」は、推論の遅れ（約 12 コマ = 0.4 秒）の見積もりと、
    # 実際に使ったコマ数が 1 つずれただけの警告で、推論中ずっと出続けるので表示しない（動作は変わらない）
    logging.getLogger("lerobot.policies.rtc.action_queue").setLevel(logging.ERROR)

    smooth = float(os.environ.get("ACTION_SMOOTH", "0"))
    if 0 < smooth < 1:
        install_action_smoothing(smooth)

for module in patched:
    module.log_say = log_say
threading.Thread(target=ticker, daemon=True).start()
entry.main()
