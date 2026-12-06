"""学習したモデルを使わずに、実機で仕分けをする（動きの作り方は scripted_pick_lib.py、シミュレーションは scripted_pick_sim.py）。

1 回の流れ：開始の姿勢で前方カメラを 1 枚撮る → スポンジを色で見つける → 台の上の位置 (x, y) に変換 →
逆運動学でつかむ関節角を求める → 計画を表示し、Enter を待つ → 決まった手順で動かす
（上で待つ → 下げる → 閉じる → 持ち上げる → 入れ物の上へ → 開く → 開始の姿勢へ戻る）

使い方は scripted_pick.sh から（ポート・カメラは env_2cam.sh の値を使う）：
  scripts/scripted_pick.sh --no-robot        → ロボットにつながず、カメラだけで「見つける・計画」まで（動きは保存）
  scripts/scripted_pick.sh                   → 実機で動かす（色は自動。1 回ごとに Enter で実行）
  scripts/scripted_pick.sh --color yellow --slow 2   → 黄色だけ、2 倍の時間をかけて動かす

安全のため：
  - 動かす前に、毎回、見つけた位置と計画を表示して Enter を待つ（s＋Enter で飛ばす、q＋Enter で終わる）
  - 1 コマで動かす量は 20 度まで（--robot.max_relative_target=20、ほかの評価と同じ）
  - 逆運動学で 1cm 以上届かない・関節の端に張り付く計画は実行しない
  - 動いている途中で Ctrl+C を押すと、その場で止まり、4 秒かけて開始の姿勢へ戻ってから終わる
    （戻る途中でもう一度 Ctrl+C を押すと、すぐに切断する。切断するとトルクが抜けて腕が落ちるので、手で支える）
  - 箱・お椀の中にあるスポンジは無視する（入れ物の上で開く位置から 11cm 以内）
台にはスポンジを 1 個だけ置く。計画のたびに、見つけた位置の画像と動き（.npz）を outputs/scripted_pick/ に保存する
（動きは python scripts/scripted_pick_sim.py --plan <npz> --video <mp4> でシミュレーションで見られる）。
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from scripted_pick_lib import HSV, KEYS, Kinematics, Planner, collect_demos, find_sponges, load_model  # noqa: E402

FPS = 30
CONTAINER_R = 0.11  # 入れ物の上で開く位置からこの距離（m）以内のスポンジは、入れ物の中とみなす
OUT = Path("outputs/scripted_pick")

parser = argparse.ArgumentParser()
parser.add_argument("--port", required=True)
parser.add_argument("--id", required=True)
parser.add_argument("--front", required=True, help="前方カメラ（/dev/v4l/by-id/...）")
parser.add_argument("--color", choices=["auto", *HSV], default="auto")
parser.add_argument("--slow", type=float, default=1.5, help="動きの時間を何倍にするか（既定 1.5、1 回 約 13 秒）")
parser.add_argument("--no-robot", action="store_true", help="ロボットにつながず、カメラだけで見つける・計画まで")
# 放す位置の pan の調整（度）。マイナスで、お手本で左に置いた位置の方向（前方カメラの画像では上）へ回る。
# 黄：お手本どおり（pan −38）だと、お椀の中で画像の下寄り（縁の近く）に落ちた（2026-12-06）ので −5 にした
parser.add_argument("--pan-yellow", type=float, default=-5.0, help="お椀の上で放す pan に足す角度（既定 −5）")
parser.add_argument("--pan-green", type=float, default=0.0, help="箱の上で放す pan に足す角度（既定 0）")
args = parser.parse_args()

kin = Kinematics(load_model().compile())
demos, grip_open, grip_close = collect_demos(kin)
planner = Planner(kin, demos, grip_open, grip_close, release_pan={"yellow": args.pan_yellow, "green": args.pan_green})
print(f"放す pan：黄 {planner.release['yellow'][0]:.1f}（調整 {args.pan_yellow:+.0f}）、"
      f"緑 {planner.release['green'][0]:.1f}（調整 {args.pan_green:+.0f}）")
container_xy = {c: kin.tip(planner.release[c])[0][:2] for c in HSV}

from lerobot.cameras.configs import Cv2Backends  # noqa: E402
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: E402

cam_cfg = OpenCVCameraConfig(index_or_path=Path(args.front), width=640, height=360, fps=30, fourcc="MJPG",
                             backend=Cv2Backends.V4L2)
robot = camera = None
if args.no_robot:
    from lerobot.cameras.opencv import OpenCVCamera

    camera = OpenCVCamera(cam_cfg)
    camera.connect()
else:
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

    # max_relative_target は float で渡す（LeRobot は isinstance(..., float) で調べるので、int の 20 だと TypeError になる）
    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.id, max_relative_target=20.0,
                                             cameras={"front": cam_cfg}))
    robot.connect()


def current_pose():
    obs = robot.get_observation()
    return np.array([obs[k] for k in KEYS])


def snapshot():
    """前方カメラの画像（BGR）。撮る前に少し待って、自動露出を落ち着かせる"""
    time.sleep(1.0)
    rgb = camera.read_latest() if camera else robot.get_observation()["front"]
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def send(v):
    robot.send_action({k: float(x) for k, x in zip(KEYS, v)})


def move(traj):
    """関節角の列を 30Hz で送る"""
    for v in traj:
        t = time.perf_counter()
        send(v)
        time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t)))


def go_to(target, sec):
    a = current_pose()
    s = (1 - np.cos(np.linspace(0, np.pi, max(1, int(sec * FPS)) + 1)[1:])) / 2
    move([a + (target - a) * t for t in s])


def choose(bgr):
    """入れ物の外にあるスポンジを、色ごとに探す。[(色, 画素, 面積, 台の上の位置)]（大きい順）"""
    found = []
    for c in HSV if args.color == "auto" else [args.color]:
        for uv, area in find_sponges(bgr, c):
            xy = planner.pixel_to_xy(uv)
            inside = [k for k, p in container_xy.items() if np.linalg.norm(xy - p) < CONTAINER_R]
            if not inside:
                found.append((c, uv, area, xy))
    return sorted(found, key=lambda x: -x[2])


def annotate(bgr, found, pl):
    img = bgr.copy()
    for i, (c, uv, area, xy) in enumerate(found):
        cv2.circle(img, (int(uv[0]), int(uv[1])), 10, (0, 0, 255) if i == 0 else (128, 128, 128), 2)
        cv2.putText(img, f"{c} ({xy[0] * 100:.0f},{xy[1] * 100:.0f})cm", (int(uv[0]) + 12, int(uv[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    if pl:
        cv2.putText(img, f"pan {pl['grasp'][0]:.0f}  ik {pl['ik_err'] * 100:.1f}cm", (8, 350),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img


OUT.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
try:
    if robot:
        print("開始の姿勢へ 3 秒かけて動かす")
        go_to(np.r_[planner.rest[:5], grip_close], 3.0)
    n = 0
    while True:
        bgr = snapshot()
        found = choose(bgr)
        name = OUT / f"real_{stamp}_{n:02d}"
        if not found:
            cv2.imwrite(f"{name}.jpg", annotate(bgr, [], None))
            cmd = input(f"スポンジが見つからない（画像：{name}.jpg）。置いて Enter で撮り直す／q＋Enter で終わる：")
            if cmd.strip() == "q":
                break
            continue
        c, uv, area, xy = found[0]
        pl = planner.plan(uv)
        start = current_pose() if robot else None
        traj, marks = planner.trajectory(pl, c, fps=FPS, slow=args.slow, start=start)
        cv2.imwrite(f"{name}.jpg", annotate(bgr, found, pl))
        np.savez(f"{name}.npz", traj=traj, marks=np.array(marks, dtype=object), color=c, target=pl["target"],
                 uv=uv, grasp=pl["grasp"])
        print(f"\n[{n}] {c}：画素 ({uv[0]:.0f}, {uv[1]:.0f})、面積 {area} → 台の上 ({xy[0] * 100:.1f}, {xy[1] * 100:.1f}) cm")
        print(f"    つかむ姿勢 pan {pl['grasp'][0]:.1f} lift {pl['grasp'][1]:.1f} elbow {pl['grasp'][2]:.1f} "
              f"wflex {pl['grasp'][3]:.1f} roll {pl['grasp'][4]:.1f}（近いお手本 {pl['nearest_ep']}）")
        print(f"    逆運動学の残り {pl['ik_err'] * 100:.2f} cm、動き {len(traj) / FPS:.1f} 秒、画像 {name}.jpg")
        if len(found) > 1:
            print(f"    ほかにも {len(found) - 1} 個見つかった（大きいものを選んだ。台にはスポンジを 1 個だけ置く）")
        ok = pl["ik_err"] < 0.01 and not pl["at_limit"]
        if not ok:
            print("    届かない・関節の端に張り付く計画なので、実行しない")
        if not robot:
            cmd = input("Enter で次を撮る／q＋Enter で終わる：")
        elif ok:
            cmd = input("Enter で実行／s＋Enter で飛ばす／q＋Enter で終わる：")
            if cmd.strip() == "":
                move(traj)
                print("    終わり")
        else:
            cmd = input("Enter で撮り直す／q＋Enter で終わる：")
        if cmd.strip() == "q":
            break
        n += 1
except KeyboardInterrupt:
    if robot:
        print("\n止めた。4 秒かけて開始の姿勢へ戻す（もう一度 Ctrl+C ですぐ切断。腕が落ちるので支える）")
        try:
            hold = current_pose()
            move([hold] * FPS)
            go_to(np.r_[planner.rest[:5], hold[5]], 4.0)
        except KeyboardInterrupt:
            pass
finally:
    if robot:
        robot.disconnect()
    if camera:
        camera.disconnect()
