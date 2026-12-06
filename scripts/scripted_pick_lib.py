"""学習したモデルを使わない仕分け（scripted_pick_sim.py・scripted_pick.py 共通の部分）。

前方カメラの画像からスポンジの位置（画素）を色で見つけ、台の上の位置 (x, y) に変換し、
逆運動学でつかむ関節角を求めて、決まった手順の関節角の列を作る。
画素 → 台の上の位置の変換・つかむ高さ・手先の向き・入れ物の上で開く姿勢は、
お手本（so101_sort_2cam_v3_trim の 40 回）から求める（学習はしない）。

関節角は LeRobot の SO-101 の値（度、範囲の中央が 0 度。グリッパーは 0＝閉〜100＝開）。
先端位置の計算には MuJoCo の SO-101 モデル（TheRobotStudio/SO-ARM100 の new calib）を使う（replay_sim.py と同じ対応）。
"""

from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
KEYS = [f"{j}.pos" for j in JOINTS]  # LeRobot の関節名
OPEN = 25  # グリッパーの指令値がこれより大きいと「開いている」
# スポンジの色の範囲（OpenCV の HSV）。左に置いた黄色は画像の上の端で緑っぽく写るので、色合い・鮮やかさは広めにとる
# 明るさは 160 以上（机の木目は 色合い 20 前後・明るさ 120〜150 で、黄色の範囲に入ってしまうため。2026-12-06）
HSV = {"green": ((45, 80, 80), (85, 255, 255)), "yellow": ((18, 55, 160), (50, 255, 255))}
MIN_AREA = 300  # これより小さい色のかたまりは、スポンジとみなさない（画素数）
# 探さない範囲（画素、u < 260 かつ v < 120）：ロボットの根元のまわり。黄緑色の物が常に写っていて、黄色と間違える
# （お手本 32 回目・2026-12-06 の画像）。お手本のスポンジはこの範囲に置かれていない
IGNORE_U, IGNORE_V = 260, 120
HOVER = 0.06  # つかむ前に上で待つ高さ（つかむ高さから、m）
# 運ぶ高さ（つかむ高さから、m）。この高さのまま入れ物の真上まで回し、そこで下げて放す。
# お手本で運ぶ間の先端の最高点は つかむ高さ＋約 12cm（黄の中央値、緑は約 11cm）。
# 8cm で持ち上げて関節角をそのまま補間したら、お椀のふちより低く動いてぶつかった（2026-12-06、黄）
CARRY = 0.13
MODEL = Path.home() / "work/robo/models/SO-ARM100/Simulation/SO101/scene.xml"
REPO = "mino/so101_sort_2cam_v3_trim"
CACHE = Path("outputs/scripted_pick/calib.npz")  # お手本から集めた値の保存先（実行した場所が基準）


def load_model(path=MODEL, size=None):
    spec = mujoco.MjSpec.from_file(str(path))
    spec.compiler.meshdir = str(Path(path).parent / "assets")
    if size:
        spec.visual.global_.offwidth, spec.visual.global_.offheight = size
    return spec


class Kinematics:
    """関節角度（LeRobot の値）↔ グリッパー先端の位置"""

    def __init__(self, model):
        self.model, self.data = model, mujoco.MjData(model)
        self.qadr = [model.jnt_qposadr[model.joint(n).id] for n in JOINTS]
        self.ranges = np.array([model.jnt_range[model.joint(n).id] for n in JOINTS])
        mujoco.mj_forward(model, self.data)
        self.base = self.data.joint("shoulder_pan").xanchor[:2].copy()  # 肩の回転軸の位置（台の上、m）

    def to_qpos(self, v):
        r = self.ranges
        q = np.deg2rad(v[:5])
        g = r[5, 0] + (r[5, 1] - r[5, 0]) * np.clip(v[5], 0, 100) / 100
        return np.clip(np.append(q, g), r[:, 0], r[:, 1])

    def tip(self, v):
        """関節角度 v のときのグリッパー先端の位置と向き（回転行列）"""
        self.data.qpos[self.qadr] = self.to_qpos(v)
        mujoco.mj_forward(self.model, self.data)
        s = self.data.site("gripperframe")
        return s.xpos.copy(), s.xmat.reshape(3, 3).copy()


def find_sponges(bgr, color, min_area=MIN_AREA):
    """前方カメラの画像（BGR）から、その色のかたまりを大きい順に [(中心の画素, 面積), ...] で返す
    （min_area 未満と、探さない範囲の中のものは除く）"""
    m = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), *HSV[color])
    m[:IGNORE_V, :IGNORE_U] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = [(cen[i], int(st[i, cv2.CC_STAT_AREA])) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]
    return sorted(out, key=lambda x: -x[1])


def find_sponge(bgr, color):
    """いちばん大きいかたまりの (中心の画素, 面積)。見つからなければ (None, 0)。お手本は画像の端で小さく写る回もあるので面積は問わない"""
    found = find_sponges(bgr, color, min_area=1)
    return found[0] if found else (None, 0)


def collect_demos(kin, repo=REPO, cache=CACHE, use_cache=True):
    """お手本ごとに：エピソード番号・色・スポンジの画素位置・つかんだ姿勢・その先端・手先の向き・放した姿勢・開始の姿勢。
    グリッパーの開く・閉じる指令値も返す。1 回目に集めた値は cache に保存し、次からはそれを使う"""
    if use_cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["demos"]), float(z["grip_open"]), float(z["grip_close"])
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo)
    ep_col = np.array(ds.hf_dataset["episode_index"])
    state = np.stack([np.asarray(v, dtype=float) for v in ds.hf_dataset["observation.state"]])
    action = np.stack([np.asarray(v, dtype=float) for v in ds.hf_dataset["action"]])
    tasks = list(ds.meta.tasks.index)
    task_col = np.array(ds.hf_dataset["task_index"])
    demos = []
    for ep in np.unique(ep_col):
        idx = np.where(ep_col == ep)[0]
        op = action[idx, 5] > OPEN
        k = next((t for t in range(1, len(op)) if op[t - 1] and not op[t]), None)  # 最初に「開→閉」になったコマ
        rel = [t for t in range(1, len(op)) if not op[t - 1] and op[t]]  # 「閉→開」になったコマ（最後が放した瞬間）
        if k is None or not rel:
            continue
        g = state[idx[min(k + 5, len(idx) - 1)]]  # 閉じる指令の少し後＝つかんだ姿勢
        c = "yellow" if "yellow" in tasks[int(task_col[idx[0]])] else "green"
        img = ds[int(idx[0])]["observation.images.front"]
        bgr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1].copy()
        uv, _ = find_sponge(bgr, c)
        if uv is None:
            print(f"お手本 {ep}：スポンジが見つからないので使わない")
            continue
        p, R = kin.tip(g)
        demos.append(dict(ep=int(ep), color=c, uv=uv, grasp=g, tip=p, axis=R[:, 2],
                          release=state[idx[rel[-1]]], rest=state[idx[0]]))
    grip_open = float(np.median(action[action[:, 5] > OPEN, 5]))
    grip_close = float(np.percentile(action[:, 5], 5))  # 閉じる指令（お手本で閉じきったときの値）
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, demos=np.array(demos, dtype=object), grip_open=grip_open, grip_close=grip_close)
    return demos, grip_open, grip_close


class Planner:
    def __init__(self, kin, demos, grip_open, grip_close, exclude=None, release_pan=None):
        """exclude：このエピソードのお手本は使わない（確かめるとき用）
        release_pan：入れ物の上で放す姿勢の pan に足す角度（度、色ごと。マイナスでお手本の左に置いた位置の方向へ回る）"""
        self.kin, self.grip_open, self.grip_close = kin, grip_open, grip_close
        self.all = demos
        self.demos = [d for d in demos if d["ep"] != exclude]
        self.uv = np.array([d["uv"] for d in self.demos])
        xyz = np.array([d["tip"] for d in self.demos])
        self.H, _ = cv2.findHomography(self.uv.astype(np.float32), xyz[:, :2].astype(np.float32), 0)
        # つかむ高さ：お手本の中央値（モデルの机の高さは実機とずれるので使わない）
        self.grasp_z = float(np.median([d["tip"][2] for d in demos]))
        self.rest = np.median([d["rest"] for d in demos], axis=0)  # 開始の姿勢
        self.release = {c: np.median([d["release"] for d in demos if d["color"] == c], axis=0) for c in HSV}
        for c, off in (release_pan or {}).items():
            self.release[c][0] += off
        # 入れ物の真上（運ぶ高さ）の姿勢：放す姿勢の先端の真上。手先の向き・手首の回転は放す姿勢と同じ
        self.above = {}
        for c, v in self.release.items():
            p, R = kin.tip(v)
            self.above[c], _ = self.ik(np.r_[p[:2], self.grasp_z + CARRY], v, R[:, 2], v[4])

    def pixel_to_xy(self, uv):
        return cv2.perspectiveTransform(np.array([[uv]], np.float32), self.H)[0, 0]

    def ik(self, target, init, axis_ref, roll):
        """先端を target（m）に置く関節角（度）。手先の向きはお手本に近づけ、手首の回転は roll に固定"""
        kin = self.kin

        def res(q4):
            p, R = kin.tip(np.r_[q4, roll, self.grip_open])
            return np.r_[(p - target) * 100, (R[:, 2] - axis_ref) * 2]  # 1cm ≒ 向きの 0.5（約 29 度）

        lo, hi = np.rad2deg(kin.ranges[:4, 0]), np.rad2deg(kin.ranges[:4, 1])
        r = least_squares(res, np.clip(init[:4], lo + 1e-3, hi - 1e-3), bounds=(lo, hi))
        v = np.r_[r.x, roll, self.grip_open]
        return v, float(np.linalg.norm(kin.tip(v)[0] - target))

    def plan(self, uv):
        """画素位置 uv から、上で待つ・つかむ・持ち上げる姿勢を作る。
        初期値・手先の向き・手首の回転は、画素が近いお手本 3 回から"""
        xy = self.pixel_to_xy(uv)
        near = np.argsort(np.linalg.norm(self.uv - uv, axis=1))[:3]
        axis_ref = np.mean([self.demos[i]["axis"] for i in near], axis=0)
        axis_ref /= np.linalg.norm(axis_ref)
        roll = float(np.mean([self.demos[i]["grasp"][4] for i in near]))
        target = np.array([xy[0], xy[1], self.grasp_z])
        grasp, err = self.ik(target, self.demos[near[0]]["grasp"], axis_ref, roll)
        hover, _ = self.ik(target + [0, 0, HOVER], grasp, axis_ref, roll)
        lift, _ = self.ik(target + [0, 0, CARRY], grasp, axis_ref, roll)
        at_limit = bool(np.any(np.isclose(np.deg2rad(grasp[:4]), self.kin.ranges[:4, 0], atol=1e-2)
                               | np.isclose(np.deg2rad(grasp[:4]), self.kin.ranges[:4, 1], atol=1e-2)))
        return dict(target=target, grasp=grasp, hover=hover, lift=lift, ik_err=err, at_limit=at_limit,
                    nearest_ep=[self.demos[i]["ep"] for i in near])

    def transit(self, a, b, n):
        """姿勢 a から b へ、先端の高さを運ぶ高さに保ったまま、肩の軸のまわりを回る n コマの関節角（グリッパーは a のまま）。
        各コマで逆運動学を解く（手先の向き・手首の回転は a と b の間を補間）"""
        kin = self.kin
        (pa, Ra), (pb, Rb) = kin.tip(a), kin.tip(b)
        da, db = pa[:2] - kin.base, pb[:2] - kin.base
        ang_a, ang_b = np.arctan2(da[1], da[0]), np.arctan2(db[1], db[0])
        ang_b = ang_a + (ang_b - ang_a + np.pi) % (2 * np.pi) - np.pi  # 近い向きに回る
        ra, rb = np.linalg.norm(da), np.linalg.norm(db)
        z = self.grasp_z + CARRY
        out, prev = [], a
        for s in (1 - np.cos(np.linspace(0, np.pi, n + 1)[1:])) / 2:
            ang, r = ang_a + (ang_b - ang_a) * s, ra + (rb - ra) * s
            target = np.r_[kin.base + r * np.array([np.cos(ang), np.sin(ang)]), z]
            axis = Ra[:, 2] * (1 - s) + Rb[:, 2] * s
            v, _ = self.ik(target, prev, axis / np.linalg.norm(axis), a[4] + (b[4] - a[4]) * s)
            prev = v
            out.append(np.r_[v[:5], a[5]])
        return out

    def trajectory(self, pl, color, fps=30, slow=1.0, start=None):
        """決まった手順の関節角の列（度）と、各区間の終わりのコマ番号。区間の両端はゆっくり（cos で補間）。
        slow：時間を何倍にするか。start：開始の姿勢（省略時はお手本の開始姿勢）
        手順：上で待つ → 下げる → 閉じる → 運ぶ高さまで上げる → 高さを保って入れ物の真上へ → 下げる → 開く
              → 入れ物の真上へ上げる → 開始の姿勢へ"""
        o, c = self.grip_open, self.grip_close
        w = lambda v, g: np.r_[v[:5], g]
        s0 = self.rest if start is None else start
        keys = [("rest", w(s0, s0[5]), 0), ("hover", w(pl["hover"], o), 2.0), ("grasp_open", w(pl["grasp"], o), 1.0),
                ("grasp_close", w(pl["grasp"], c), 0.6), ("lift", w(pl["lift"], c), 1.0),
                ("transit", w(self.above[color], c), 2.0), ("over_container", w(self.release[color], c), 0.8),
                ("release", w(self.release[color], o), 0.5), ("rise", w(self.above[color], o), 0.8),
                ("return", w(self.rest, c), 2.0)]
        out, marks = [keys[0][1]], {}
        for (_, a, _), (name, b, sec) in zip(keys, keys[1:]):
            n = max(1, int(sec * slow * fps))
            if name == "transit":
                out += self.transit(a, b, n)
            else:
                s = (1 - np.cos(np.linspace(0, np.pi, n + 1)[1:])) / 2
                out += [a + (b - a) * t for t in s]
            marks[name] = len(out) - 1
        return np.array(out), marks
