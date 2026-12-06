"""LLM（Claude Code の Fable など）から SO-101 を動かすためのサーバー。ロボットにつないだまま、命令を 1 つずつ実行する。

LLM は robot_cli.py（Bash）か robot_mcp.py（MCP）で命令を送る。命令ごとに接続・切断すると、切断のたびにトルクが抜けて腕が落ちるので、
つなぎっぱなしのこのサーバーを間に置く。位置の計算（画素 → 台の上の位置、逆運動学）はこちらで行い、
LLM は「何を・どこへ」の判断だけをする（ABEJA の検証・x.com の gclue_akira さんの例と同じ分担）。

座標（cm）：X＝ロボットの前方（肩の回転軸から）、Y＝ロボットから見て左がプラス、Z＝つかむ高さ（スポンジの真ん中）から上。
画素 → 台の上の位置の変換・つかむ高さ・手先の向き・入れ物の上で放す姿勢は、scripted_pick_lib.py と同じくお手本から求める。

命令（robot_cli.py の引数と同じ）：
  look                   前方・手首カメラを撮る。格子（5cm ごと）を描いた画像と、色で見つけたスポンジの位置を返す
  state                  関節角・手先の位置・グリッパーの値
  move_to X Y Z          手先を (X, Y, Z) cm へ。横に 3cm 以上動くときは、運ぶ高さまで上げてから回り、下ろす
  grip open|close        グリッパーを開く・閉じる。閉じたら、グリッパーの値でつかめたかを返す
  pick X Y               (X, Y) のスポンジをつかんで、運ぶ高さまで持ち上げる（上で待つ → 下げる → 閉じる → 確かめる → 上げる）
  place box|bowl         箱・お椀の上へ運ぶ高さのまま回り、下げて放し、上へ戻る
  rest                   開始の姿勢へ戻る
  record start|stop      録画を始める・止めて保存する（前方・手首を横に並べた MP4）
  quit                   開始の姿勢へ戻ってサーバーを終える（録画中なら保存する）

使い方は robot_server.sh から（ポート・カメラは env_2cam.sh の値を使う）。
  --no-robot：ロボットにつながず、カメラだけで動かす（動きは計算だけ。終わると動きを .npz に保存し、
              python scripts/scripted_pick_sim.py --plan <npz> --video <mp4> でシミュレーションで見られる）
サーバーの画面で Ctrl+C を押すと、その場で止まり、4 秒かけて開始の姿勢へ戻ってから終わる。
"""

import argparse
import json
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from scripted_pick_lib import CARRY, HOVER, HSV, KEYS, Kinematics, Planner, collect_demos, find_sponges, load_model  # noqa: E402

FPS = 30
ADDR = ("127.0.0.1", 8765)
CONTAINER = {"box": "green", "bowl": "yellow"}  # 入れ物の名前 → お手本でその入れ物に入れた色
# 入れ物の中かどうか（look の in_container と、pick で断る範囲）：
#   お椀：前方画像で赤いお椀を見つけ、その輪郭（凸包）の内側か、外側 BOWL_MARGIN 画素以内なら中とみなす。
#         はじめは「放す位置から 11cm 以内」にしていたが、お椀の中のスポンジは位置が約 8cm ずれて出るので範囲が広くなり、
#         台の上でお椀に近い黄 (20.1, 8.4)（放す位置から 9.6cm）も断った（2026-12-06）
#   箱：放す位置から BOX_R 以内。箱の中のスポンジは 4.0〜6.3cm に出た。お手本でつかんだ位置はどれも 16.9cm 以上離れている
BOX_R = 0.08
BOWL_HSV = ((0, 12), (160, 180), 60, 20)  # 赤の色合いの範囲 2 つ、鮮やかさ・明るさの下限（暗い上側も含める）
BOWL_MIN_AREA = 1500  # お椀とみなす赤のかたまりの大きさ（画素）。アームが上にあると 2 つに分かれるので、合わせて凸包をとる
BOWL_MARGIN = 20  # 画素（前方画像 640×360）。お椀の中のスポンジは輪郭の 13〜19 画素内側、お椀のそばの台の上は 92 画素外側だった
CONTAINER_R = 0.11  # お椀が画像で見つからないときだけ使う（放す位置からの距離、m）
# 手先を動かしてよい範囲：肩の回転軸からの距離 R（cm）・向き ANG（度、前方が 0、左がプラス）・高さ Z（つかむ高さから cm）。
# お手本でつかんだ位置は R 8.9〜23.7、向き −68〜+100（左に置いた回は、ロボットの左横 X 0 前後・Y 12〜16）。
# 向きはお手本の外側に 10 度ずつ、R は入れ物（26cm）の先まで余裕をとる。台の外の木（向き −98 度）は外れる。
# R の下限 9.8：これより根元に近いと、真上の運ぶ高さ（つかむ高さ＋13cm）に届かない向きがある（10cm ならどの向きも届く）。
# お手本 40 回のうち、外れるのは 39 回目（R 8.9）だけ。
# はじめは X 5〜32・Y −24〜24 の四角にしていて、お手本の 11 回分（お椀の左・根元の近く）が外れていた（2026-12-06）
LIMIT = {"R": (9.8, 32.0), "ANG": (-78.0, 110.0), "Z": (-1.0, 20.0)}
# つかめたかの判定：閉じた後のグリッパーの値がこれより大きければ、何かをはさんでいる。
# 実機（2026-12-06）：空で閉じたときは 0.7〜0.9、スポンジをつかんだときは 3.3（閉じる指令が 0 なので、スポンジがつぶれる）。
# お手本の 18〜36 は人が閉じたときの値で、ここでは使えない（最初に 10 にして、つかんでいても false になった）。
# 差が小さいので、pick では手首カメラの画像も保存して返し、LLM に目でも確かめさせる
HOLD_MIN = 2.0
OUT = Path("outputs/llm_robot")

parser = argparse.ArgumentParser()
parser.add_argument("--port", required=True)
parser.add_argument("--id", required=True)
parser.add_argument("--front", required=True, help="前方カメラ（/dev/v4l/by-id/...）")
parser.add_argument("--wrist", help="手首カメラ（/dev/v4l/by-id/...）。省略すると前方だけ")
parser.add_argument("--no-robot", action="store_true", help="ロボットにつながず、カメラだけで動かす（動きは計算だけ）")
parser.add_argument("--slow", type=float, default=1.5, help="動きの時間を何倍にするか（既定 1.5）")
parser.add_argument("--pan-yellow", type=float, default=-5.0, help="お椀の上で放す pan に足す角度（scripted_pick.py と同じ、既定 −5）")
parser.add_argument("--pan-green", type=float, default=0.0, help="箱の上で放す pan に足す角度（既定 0）")
parser.add_argument("--record", action="store_true",
                    help="起動したらすぐ録画を始める（既定では録画せず、record start／record stop の命令で始めて止める）")
args = parser.parse_args()

# ポートは、モデルの読み込みやロボットへの接続より先に取る。
# 前はロボットにつないでから取っていたので、起動中（ポートがまだない）に robot_mcp.py が「動いていない」とみて
# 2 つ目を起動し、2 つが同じシリアルポートに書いてモーターとの通信が壊れた（id 6 の Lock の書き込みに失敗。2026-12-07）。
# 先に取れば、2 つ目はロボットに触れずにここで終わり、起動中に来た命令は準備ができるまで待たされる
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    srv.bind(ADDR)
except OSError:
    sys.exit(f"ポート {ADDR[1]} はもう使われている（サーバーがすでに動いているか、起動中）")
srv.listen(5)

kin = Kinematics(load_model().compile())
demos, grip_open, grip_close = collect_demos(kin)
planner = Planner(kin, demos, grip_open, grip_close, release_pan={"yellow": args.pan_yellow, "green": args.pan_green})
H_inv = np.linalg.inv(planner.H)  # 台の上の位置（m）→ 前方カメラの画素
demo_xy = np.array([d["tip"][:2] for d in demos])
container_xy = {name: kin.tip(planner.release[c])[0][:2] for name, c in CONTAINER.items()}

from lerobot.cameras.configs import Cv2Backends  # noqa: E402
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig  # noqa: E402


def cam_cfg(path):
    return OpenCVCameraConfig(index_or_path=Path(path), width=640, height=360, fps=30, fourcc="MJPG",
                              backend=Cv2Backends.V4L2)


cams = {"front": cam_cfg(args.front)} | ({"wrist": cam_cfg(args.wrist)} if args.wrist else {})
robot, cameras = None, {}
if args.no_robot:
    for k, c in cams.items():
        cameras[k] = OpenCVCamera(c)
        cameras[k].connect()
else:
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

    # max_relative_target は float で渡す（int の 20 だと LeRobot が TypeError を出す。scripted_pick.py と同じ）
    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.id, max_relative_target=20.0, cameras=cams))
    robot.connect()

# --- 録画 -----------------------------------------------------------------
status = "start"  # 動画に重ねて書く、いま実行中の命令


class Recorder(threading.Thread):
    """前方・手首カメラを横に並べて、実時間の速さで MP4 に保存する（命令と経過時間を左上に書く）。
    カメラの最新の画像を見るだけ（read_latest）なので、ロボットの観測の読み取りには影響しない"""

    def __init__(self, cams, path, fps=15):
        super().__init__(daemon=True)
        self.cams, self.path, self.fps = cams, path, fps
        self.stop_event = threading.Event()

    def run(self):
        import imageio

        t0, n = time.time(), 0
        with imageio.get_writer(self.path, fps=self.fps, codec="libx264", quality=7, macro_block_size=1) as w:
            while not self.stop_event.is_set():
                try:
                    img = np.hstack([c.read_latest(max_age_ms=1000) for c in self.cams.values()]).copy()
                except (RuntimeError, TimeoutError):
                    time.sleep(0.05)
                    continue
                el = time.time() - t0
                text = f"{int(el // 60):02d}:{el % 60:04.1f}  {status}"
                cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                while n < int(el * self.fps) + 1:  # 遅れた分は同じ画像を足して、実時間の速さに保つ
                    w.append_data(img)
                    n += 1
                time.sleep(max(0.0, (n / self.fps) - (time.time() - t0)))


recorder = None


def cmd_record(how):
    """録画を始める・止める。はじめは起動から終わるまでしか録れず、止めるにはサーバーを終える必要があった（2026-12-07）"""
    global recorder
    if how == "start":
        if recorder:
            raise ValueError(f"もう録画中（{recorder.path}）。先に record stop")
        OUT.mkdir(parents=True, exist_ok=True)
        recorder = Recorder(robot.cameras if robot else cameras, OUT / f"video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
        recorder.start()
        print(f"録画中：{recorder.path}")
        return dict(recording=str(recorder.path.resolve()))
    if how == "stop":
        if not recorder:
            raise ValueError("録画していない")
        recorder.stop_event.set()
        recorder.join(timeout=10)
        path, recorder = recorder.path, None
        print(f"録画を保存：{path}")
        return dict(saved=str(path.resolve()))
    raise ValueError("record は start か stop")


if args.record:
    cmd_record("start")

# --- 動かす ---------------------------------------------------------------
virtual = np.r_[planner.rest[:5], grip_close]  # ロボットなしのときの「今の姿勢」
log = []  # ロボットなしのときに送った関節角の列（シミュレーションで見る用）
log_marks = {}


def current_pose():
    if robot is None:
        return virtual.copy()
    obs = robot.get_observation()
    return np.array([obs[k] for k in KEYS])


def move(traj):
    """関節角の列を 30Hz で送る"""
    global virtual
    for v in traj:
        if robot is None:
            virtual = np.asarray(v, float)
            log.append(virtual.copy())
            continue
        t = time.perf_counter()
        robot.send_action({k: float(x) for k, x in zip(KEYS, v)})
        time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t)))


def ease(a, b, sec):
    n = max(1, int(sec * args.slow * FPS))
    s = (1 - np.cos(np.linspace(0, np.pi, n + 1)[1:])) / 2
    return [a + (b - a) * t for t in s]


def secs(a, b, minimum=0.6):
    """関節角の変化が大きいほど長く（1 秒に 45 度まで）"""
    return max(minimum, float(np.max(np.abs((b - a)[:5]))) / 45.0)


def go_to(target, minimum=0.6):
    a = current_pose()
    move(ease(a, np.asarray(target, float), secs(a, target, minimum)))


# --- 座標 -----------------------------------------------------------------
def to_model(X, Y, Z):
    """cm（肩の軸から・つかむ高さから）→ モデルの座標（m）"""
    return np.array([kin.base[0] + X / 100, kin.base[1] + Y / 100, planner.grasp_z + Z / 100])


def from_model(p):
    return [round((p[0] - kin.base[0]) * 100, 1), round((p[1] - kin.base[1]) * 100, 1),
            round((p[2] - planner.grasp_z) * 100, 1)]


def pose_at(p, grip, init=None):
    """先端を p（m）に置く関節角。手先の向き・手首の回転は、台の上の位置が近いお手本 3 回から"""
    near = np.argsort(np.linalg.norm(demo_xy - p[:2], axis=1))[:3]
    axis = np.mean([demos[i]["axis"] for i in near], axis=0)
    roll = float(np.mean([demos[i]["grasp"][4] for i in near]))
    v, err = planner.ik(p, demos[near[0]]["grasp"] if init is None else init, axis / np.linalg.norm(axis), roll)
    lim = np.isclose(np.deg2rad(v[:4]), kin.ranges[:4, 0], atol=1e-2) | np.isclose(np.deg2rad(v[:4]), kin.ranges[:4, 1], atol=1e-2)
    return np.r_[v[:5], grip], err, bool(np.any(lim))


def out_of_reach(X, Y, Z=0.0):
    """動かしてよい範囲の外なら理由（文字列）、中なら None"""
    r, ang = float(np.hypot(X, Y)), float(np.degrees(np.arctan2(Y, X)))
    for k, v, unit in (("R", r, "cm"), ("ANG", ang, "度"), ("Z", Z, "cm")):
        lo, hi = LIMIT[k]
        if not lo <= v <= hi:
            name = {"R": "肩の軸からの距離", "ANG": "向き（前方 0、左がプラス）", "Z": "高さ"}[k]
            return f"{name} {v:.1f}{unit} は動かしてよい範囲 {lo:g}〜{hi:g}{unit} の外"
    return None


def check_range(X, Y, Z):
    why = out_of_reach(X, Y, Z)
    if why:
        raise ValueError(f"({X}, {Y}, {Z}) は、{why}")


def travel(goal, grip):
    """今の手先から、運ぶ高さを通って goal（m）の真上まで行く（横に 3cm 未満なら何もしない）"""
    a = current_pose()
    pa = kin.tip(a)[0]
    if np.linalg.norm(pa[:2] - goal[:2]) < 0.03:
        return
    carry_z = planner.grasp_z + CARRY
    if pa[2] < carry_z - 0.01:  # まず運ぶ高さまで真上に上げる
        up, err, _ = pose_at(np.r_[pa[:2], carry_z], grip, a)
        go_to(np.r_[up[:5], a[5]])
    # 運ぶ高さでは手首（wrist_flex）が端の 95 度に当たるが、位置は届く（scripted_pick.py も同じ姿勢で運ぶ）ので、残りだけ調べる
    top, err, _ = pose_at(np.r_[goal[:2], carry_z], grip)
    if err > 0.01:
        raise ValueError("目標の真上（運ぶ高さ）に届かない")
    a = current_pose()
    move(planner.transit(a, np.r_[top[:5], a[5]], max(1, int(2.0 * args.slow * FPS))))


# --- 命令 -----------------------------------------------------------------
def grab_frames():
    time.sleep(0.8)  # 自動露出を落ち着かせる
    if robot is None:
        return {k: c.read_latest() for k, c in cameras.items()}
    obs = robot.get_observation()
    return {k: obs[k] for k in cams}


def draw_grid(bgr, found):
    """2 倍に拡大して、台の上の 5cm ごとの格子・入れ物・見つけたスポンジを描く"""
    img = cv2.resize(bgr, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    S = 2.0

    def px(X, Y):
        q = cv2.perspectiveTransform(np.array([[to_model(X, Y, 0)[:2]]], np.float32), H_inv)[0, 0] * S
        return int(q[0]), int(q[1])

    for X in range(5, 36, 5):
        for Y in range(-25, 26, 5):
            if Y < 25:
                cv2.line(img, px(X, Y), px(X, Y + 5), (255, 255, 255), 1)
            if X < 35:
                cv2.line(img, px(X, Y), px(X + 5, Y), (255, 255, 255), 1)
            if X % 10 == 0 and Y % 10 == 0:
                u, v = px(X, Y)
                cv2.putText(img, f"{X},{Y}", (u + 3, v - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                cv2.putText(img, f"{X},{Y}", (u + 3, v - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    # 入れ物の放す位置は描かない（入れ物のあたりにはお手本がなく、画素 → 台の上の変換がずれて、印が箱の角・お椀の縁に出る）。
    # 画像で見つけたお椀の輪郭は描く（in_container と pick で断る範囲の判定に使う）
    if bowl_hull is not None:
        cv2.polylines(img, [(bowl_hull * S).astype(np.int32)], True, (255, 0, 255), 2)
        top = bowl_hull[:, 0, :][np.argmax(bowl_hull[:, 0, 1])] * S
        cv2.putText(img, "bowl", (int(top[0]) - 20, int(top[1]) + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    for f in found:
        u, v = int(f["pixel"][0] * S), int(f["pixel"][1] * S)
        cv2.circle(img, (u, v), 16, (0, 0, 255), 2)
        cv2.putText(img, f"{f['color']} ({f['X']},{f['Y']})", (u + 18, v), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(img, "X: forward cm, Y: robot's left + cm", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img


SAME_SPOT = 4.0  # 緑と黄色がこの距離（cm）以内に出たら、同じ 1 個とみなす
bowl_hull = None  # 最後に look で見つけたお椀の輪郭（前方画像の画素）


def find_bowl(bgr):
    """前方画像（BGR）から赤いお椀の輪郭（凸包、画素）を返す。見つからなければ None"""
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    (a0, a1), (b0, b1), s_min, v_min = BOWL_HSV
    hue = h[..., 0]
    m = ((((hue >= a0) & (hue <= a1)) | ((hue >= b0) & (hue <= b1))) & (h[..., 1] >= s_min) & (h[..., 2] >= v_min))
    m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= BOWL_MIN_AREA]
    if not keep:
        return None
    pts = np.vstack([np.argwhere(lab == i)[:, ::-1] for i in keep]).astype(np.float32)
    return cv2.convexHull(pts)


def xy_to_pixel(xy):
    return cv2.perspectiveTransform(np.array([[xy]], np.float32), H_inv)[0, 0]


def which_container(xy, uv=None):
    """台の上の位置 xy（m）・前方画像の画素 uv にあるものが入っている入れ物の名前（なければ None）"""
    if np.linalg.norm(xy - container_xy["box"]) < BOX_R:
        return "box"
    if bowl_hull is None:  # お椀が見つからなかったときは、前の決め方（放す位置からの距離）
        return "bowl" if np.linalg.norm(xy - container_xy["bowl"]) < CONTAINER_R else None
    uv = xy_to_pixel(xy) if uv is None else uv
    return "bowl" if cv2.pointPolygonTest(bowl_hull, (float(uv[0]), float(uv[1])), True) > -BOWL_MARGIN else None


def cmd_look():
    global bowl_hull
    frames = grab_frames()
    bgr = cv2.cvtColor(frames["front"], cv2.COLOR_RGB2BGR)
    bowl_hull = find_bowl(bgr)
    found, far = [], 0
    for c in HSV:
        for uv, area in find_sponges(bgr, c):
            xy = planner.pixel_to_xy(uv)
            X, Y, _ = from_model(np.r_[xy, planner.grasp_z])
            # 腕が届く範囲の外は返さない（画像の左端の台の外の木が、黄色として X −2.5 cm に出た。2026-12-06）
            if out_of_reach(X, Y):
                far += 1
                continue
            found.append(dict(color=c, X=X, Y=Y, area=area, pixel=[round(float(uv[0])), round(float(uv[1]))],
                              in_container=which_container(xy, uv)))
    # 緑は、白い箱の中や持ち上げたときに黄色寄り（色合い 47 前後）に写り、黄色の範囲（〜50）にも入る。
    # 同じ場所に緑と黄色が出たら 1 個にまとめ、色は「どちらか不明」として画像で確かめさせる
    for g in [f for f in found if f["color"] == "green"]:
        for y in [f for f in found if f["color"] == "yellow"]:
            if np.hypot(g["X"] - y["X"], g["Y"] - y["Y"]) < SAME_SPOT and y in found and g in found:
                found.remove(y)
                g["color"] = "green_or_yellow"
                g["area"] = max(g["area"], y["area"])
    # ロボットなし（--no-robot）では、試すたびに画像が増えないよう、look_norobot_*.jpg に上書きする
    # （カメラは本物なので、見つけ方を確かめるのに画像は要る）
    stamp = datetime.now().strftime("%H%M%S") if robot else "norobot"
    paths = {}
    for k, rgb in frames.items():
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if k == "front":
            img = draw_grid(img, found)
        paths[k] = str((OUT / f"look_{stamp}_{k}.jpg").resolve())
        cv2.imwrite(paths[k], img)
    cont = {n: from_model(np.r_[xy, planner.grasp_z])[:2] for n, xy in container_xy.items()}
    # 毎回同じ説明は返さない（look のたびに同じ文が LLM に渡るので）。MCP のツールの説明と、指示文（docs/llm_robot.md）に書く。
    # ここでは、その回だけのことを返す
    notes = []
    if far:
        notes.append(f"腕が届く範囲の外の色のかたまり {far} 個は除いた")
    if bowl_hull is None:
        notes.append("お椀が画像で見つからなかったので、お椀の中かどうかは放す位置から 11cm 以内で決めた")
    return dict(images=paths, sponges=found, containers=cont) | (dict(note="。".join(notes)) if notes else {})


def cmd_state():
    v = current_pose()
    return dict(joints={k: round(float(x), 1) for k, x in zip(KEYS, v)}, tip_cm=from_model(kin.tip(v)[0]),
                gripper=round(float(v[5]), 1))


def cmd_move_to(X, Y, Z):
    X, Y, Z = float(X), float(Y), float(Z)
    check_range(X, Y, Z)
    goal = to_model(X, Y, Z)
    g = current_pose()[5]
    v, err, _ = pose_at(goal, g)  # 高いところでは手首が端に当たるが、位置が届けばよい
    if err > 0.01:
        raise ValueError(f"届かない（逆運動学の残り {err * 100:.1f} cm）")
    travel(goal, g)
    v, err, lim = pose_at(goal, g, current_pose())
    go_to(np.r_[v[:5], g])
    return cmd_state()


def cmd_grip(how):
    if how not in ("open", "close"):
        raise ValueError("grip は open か close")
    a = current_pose()
    b = np.r_[a[:5], grip_open if how == "open" else grip_close]
    move(ease(a, b, 0.6))
    if how == "close":
        move([b] * int(0.5 * FPS))  # 閉じきるのを待つ
        log_marks.setdefault("grasp_close", len(log) - 1)
    elif "grasp_close" in log_marks:
        log_marks.setdefault("release", len(log) - 1)
    out = cmd_state()
    if how == "close":
        if robot is None:
            out["holding"] = None
            out["note"] = "ロボットなしなので、つかめたかはわからない"
        else:
            out["holding"] = out["gripper"] > HOLD_MIN
            out["note"] = (f"グリッパーの値 {out['gripper']}（{HOLD_MIN} より大きければ、はさんでいる。"
                           "空で閉じると 0.7〜0.9、スポンジをつかむと 3 前後。差が小さいので、手首カメラの画像でも確かめる）")
    return out


def cmd_pick(X, Y):
    X, Y = float(X), float(Y)
    check_range(X, Y, 0)
    goal = to_model(X, Y, 0)
    # 入れ物の中のものはつかまない。入れ物のあたりにはお手本がなく、中のスポンジは台より高いので、
    # 画素 → 台の上の位置の変換が大きくずれる（お椀の中の黄色が、放す位置から X で約 8cm 手前に出た。2026-12-06）。
    # お椀の輪郭のすぐ外（BOWL_MARGIN 画素以内）も、縁にぶつかるおそれがあるので断る
    global bowl_hull
    if bowl_hull is None:
        bowl_hull = find_bowl(cv2.cvtColor(grab_frames()["front"], cv2.COLOR_RGB2BGR))
    near = which_container(goal[:2])
    if near:
        raise ValueError(f"{near} の中か縁のすぐそばなので、つかまない（入れ物のあたりは位置がずれ、縁にぶつかるおそれがある）")
    grasp, err, lim = pose_at(goal, grip_open)
    if err > 0.01 or lim:
        raise ValueError(f"届かない（逆運動学の残り {err * 100:.1f} cm{'、関節の端' if lim else ''}）")
    hover, _, _ = pose_at(goal + [0, 0, HOVER], grip_open, grasp)
    travel(goal, current_pose()[5])
    go_to(hover, 1.5)  # 上で待つ（ここで開く）
    go_to(grasp, 1.0)  # 下げる
    out = cmd_grip("close")
    lift, _, _ = pose_at(goal + [0, 0, CARRY], grip_close, grasp)
    go_to(np.r_[lift[:5], current_pose()[5]], 1.0)
    out |= dict(tip_cm=cmd_state()["tip_cm"])
    # 持ち上げた後の手首カメラ：グリッパーの間にスポンジが写っていれば、つかめている。
    # ロボットなし（--no-robot）では腕が動かず、意味のない画像になるので撮らない
    frames = grab_frames() if robot else {}
    if "wrist" in frames:
        path = OUT / f"pick_{datetime.now().strftime('%H%M%S')}_wrist.jpg"
        cv2.imwrite(str(path), cv2.cvtColor(frames["wrist"], cv2.COLOR_RGB2BGR))
        out["wrist_image"] = str(path.resolve())
    return out


def cmd_place(name):
    if name not in CONTAINER:
        raise ValueError(f"place は {' か '.join(CONTAINER)}")
    c = CONTAINER[name]
    g = current_pose()[5]
    above = np.r_[planner.above[c][:5], g]
    p = kin.tip(above)[0]
    travel(p, g)
    go_to(above, 0.8)
    go_to(np.r_[planner.release[c][:5], g], 0.8)  # 放す高さへ下げる
    cmd_grip("open")
    go_to(np.r_[planner.above[c][:5], grip_open], 0.8)  # 上へ戻る
    # アームは入れ物の真上に残り、前方カメラから中のスポンジが隠れる（2026-12-06、お椀の黄色が見つからなかった）
    return cmd_state() | dict(note="アームは入れ物の真上にある。入ったか確かめるときは rest してから look する")


def cmd_rest():
    a = current_pose()
    pa = kin.tip(a)[0]
    if pa[2] < planner.grasp_z + 0.04:  # 台に近いときは、先に真上へ上げる
        up, _, _ = pose_at(np.r_[pa[:2], planner.grasp_z + HOVER], a[5], a)
        go_to(up)
    go_to(np.r_[planner.rest[:5], grip_close], 1.5)
    return cmd_state()


COMMANDS = dict(look=cmd_look, state=cmd_state, move_to=cmd_move_to, grip=cmd_grip, pick=cmd_pick, place=cmd_place,
                rest=cmd_rest, record=cmd_record)


def save_log():
    if robot is None and log:
        name = OUT / f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
        marks = {"grasp_close": log_marks.get("grasp_close", len(log)), "release": log_marks.get("release", len(log))}
        np.savez(name, traj=np.array(log), marks=np.array(marks, dtype=object), color="green",
                 target=kin.tip(log[marks["grasp_close"]] if marks["grasp_close"] < len(log) else log[0])[0])
        print(f"動きを保存：{name}（python scripts/scripted_pick_sim.py --plan {name} --video ...）")


OUT.mkdir(parents=True, exist_ok=True)
try:
    if robot:
        print("開始の姿勢へ 3 秒かけて動かす")
        a = current_pose()
        move(ease(a, np.r_[planner.rest[:5], grip_close], 3.0 / args.slow))
    print(f"命令を待っています（{ADDR[0]}:{ADDR[1]}）。止めるときは Ctrl+C")
    while True:
        conn, _ = srv.accept()
        with conn:
            line = conn.makefile().readline()
            if not line.strip():  # つないですぐ切っただけ（robot_mcp.py の起動待ちの確認など）。前は json.loads で落ちた
                continue
            req = json.loads(line)
            cmd, cargs = req.get("cmd"), req.get("args", [])
            print(f"> {cmd} {' '.join(map(str, cargs))}", flush=True)
            status = f"{cmd} {' '.join(map(str, cargs))}"
            if cmd == "quit":
                res = dict(ok=True, result=cmd_rest() | {"note": "サーバーを終える"})
            elif cmd not in COMMANDS:
                res = dict(ok=False, error=f"命令は {', '.join([*COMMANDS, 'quit'])} のどれか")
            else:
                try:
                    res = dict(ok=True, result=COMMANDS[cmd](*cargs))
                except (ValueError, TypeError) as e:
                    res = dict(ok=False, error=str(e))
            print(f"  {json.dumps(res, ensure_ascii=False)[:300]}", flush=True)
            conn.sendall((json.dumps(res, ensure_ascii=False) + "\n").encode())
            if cmd == "quit":
                break
except KeyboardInterrupt:
    if robot:
        print("\n止めた。4 秒かけて開始の姿勢へ戻す（もう一度 Ctrl+C ですぐ切断。腕が落ちるので支える）")
        try:
            hold = current_pose()
            move([hold] * FPS)
            a = current_pose()
            s = (1 - np.cos(np.linspace(0, np.pi, 4 * FPS + 1)[1:])) / 2
            b = np.r_[planner.rest[:5], hold[5]]
            move([a + (b - a) * t for t in s])
        except KeyboardInterrupt:
            pass
finally:
    srv.close()
    save_log()
    if recorder:
        cmd_record("stop")
    if robot:
        robot.disconnect()
    for c in cameras.values():
        c.disconnect()
