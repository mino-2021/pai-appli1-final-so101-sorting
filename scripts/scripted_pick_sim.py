"""学習したモデルを使わない仕分けを、シミュレーションで確かめる（動きの作り方は scripted_pick_lib.py）。

使い方（このリポジトリのフォルダで実行）：
  python scripts/scripted_pick_sim.py --loo              → お手本を 1 回ずつ抜いて、つかむ位置の誤差を調べる
  python scripts/scripted_pick_sim.py 2 --video outputs/sim/scripted_pick/pick_ep02.mp4
      → お手本 2 回目の最初の画像からスポンジを見つけて動きを作り、MuJoCo で再生して動画に保存
        （このお手本は計算に使わない。スポンジはお手本で実際につかんだ位置に置き、
          つかむ位置が 2.5cm 以上ずれたら、つかめなかった扱いにする）
  python scripts/scripted_pick_sim.py 2                  → 画面に表示（繰り返し再生）
  python scripts/scripted_pick_sim.py --plan outputs/scripted_pick/xxx.npz --video ...
      → scripted_pick.py（実機）が保存した動きを再生する

物理計算はせず、関節角度をそのまま置いて表示する（replay_sim.py と同じ）。スポンジを本当につかめるかは実機でしかわからない。
お手本から集めた値は outputs/scripted_pick/calib.npz に保存し、次からはそれを使う（作り直すときは --recalib）。
必要なパッケージ：lerobot の venv に入っている mujoco・scipy・opencv・imageio（--video のとき）
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from scripted_pick_lib import JOINTS, Kinematics, Planner, collect_demos, load_model  # noqa: E402

SPONGE = [0.035, 0.025, 0.015]  # スポンジの大きさ（半分の長さ、m）
GRASP_OK = 0.025  # つかむ位置のずれがこれ以下なら、つかめた扱い（m）

parser = argparse.ArgumentParser()
parser.add_argument("episode", type=int, nargs="?", default=0)
parser.add_argument("--loo", action="store_true", help="お手本を 1 回ずつ抜いて誤差を調べる")
parser.add_argument("--plan", help="scripted_pick.py が保存した動き（.npz）を再生する")
parser.add_argument("--recalib", action="store_true", help="お手本から値を集め直す")
parser.add_argument("--video", help="指定すると画面を出さずに、この名前の MP4 に保存して終了")
parser.add_argument("--size", default="1280x720")
parser.add_argument("--camera", default="180,-25,0.7", help="動画の視点：方位角（度）,仰角（度）,距離（m）")
args = parser.parse_args()

WIDTH, HEIGHT = (int(x) for x in args.size.split("x"))
spec = load_model(size=(WIDTH, HEIGHT))
kin = Kinematics(spec.compile())
demos, grip_open, grip_close = collect_demos(kin, use_cache=not args.recalib)

if args.loo:
    rows = []
    for d in demos:
        pl = Planner(kin, demos, grip_open, grip_close, exclude=d["ep"]).plan(d["uv"])
        e = np.linalg.norm(kin.tip(pl["grasp"])[0][:2] - d["tip"][:2]) * 100
        rows.append((d["ep"], d["color"], d["grasp"][0], pl["grasp"][0], e, pl["ik_err"] * 100, pl["at_limit"]))
    e = np.array([r[4] for r in rows])
    left = np.array([r[2] < -50 for r in rows])
    print(f"お手本 {len(demos)} 回")
    print(f"つかむ位置の水平のずれ：中央値 {np.median(e):.1f} cm / 90% {np.percentile(e, 90):.1f} / 最大 {e.max():.1f}"
          f"（左 {np.median(e[left]):.1f}、その他 {np.median(e[~left]):.1f}）")
    print(f"{GRASP_OK * 100:.1f} cm 以内（つかめた扱い）：{(e <= GRASP_OK * 100).sum()}/{len(e)}")
    print(f"逆運動学で届かなかった量：最大 {max(r[5] for r in rows):.2f} cm、関節の端に張り付いた回：{sum(r[6] for r in rows)}")
    print(" ep  色      pan(お手本)  pan(計画)  ずれcm")
    for r in rows:
        print(f"{r[0]:3d}  {r[1]:6s}  {r[2]:9.1f}  {r[3]:9.1f}  {r[4]:6.1f}")
    raise SystemExit

planner = Planner(kin, demos, grip_open, grip_close)
if args.plan:  # 実機で作った動き：スポンジは計画したつかむ位置に置く
    z = np.load(args.plan, allow_pickle=True)
    traj, marks, color = z["traj"], z["marks"].item(), str(z["color"])
    target = z["target"]
    sponge_xy, grabbed = target[:2], True
    print(f"{args.plan}：{color}、つかむ位置 ({target[0] * 100:.1f}, {target[1] * 100:.1f}) cm")
else:
    d = next(x for x in demos if x["ep"] == args.episode)
    planner_ex = Planner(kin, demos, grip_open, grip_close, exclude=d["ep"])  # このお手本は計算に使わない
    pl = planner_ex.plan(d["uv"])
    traj, marks = planner_ex.trajectory(pl, d["color"])
    color, target = d["color"], pl["target"]
    miss = np.linalg.norm(kin.tip(pl["grasp"])[0][:2] - d["tip"][:2])
    sponge_xy, grabbed = d["tip"][:2], miss <= GRASP_OK
    print(f"お手本 {args.episode}（{color}）：スポンジの画素 ({d['uv'][0]:.0f}, {d['uv'][1]:.0f}) → 台の上 "
          f"({target[0] * 100:.1f}, {target[1] * 100:.1f}) cm、pan {pl['grasp'][0]:.1f}（お手本 {d['grasp'][0]:.1f}）")
    print(f"お手本でつかんだ位置とのずれ {miss * 100:.1f} cm → {'つかめた扱い' if grabbed else 'つかめなかった扱い'}")

# 物体を置く：机（つかむ高さ − スポンジの厚さの半分）・入れ物の目印・スポンジ・計画したつかむ位置（赤い点）
table_z = planner.grasp_z - SPONGE[2]
spec.geom("floor").pos = [0, 0, table_z - 0.003]
VISUAL = dict(contype=0, conaffinity=0)
for c, rgba, geom, size in [("green", [0.9, 0.9, 0.95, 0.4], mujoco.mjtGeom.mjGEOM_BOX, [0.10, 0.075, 0.002]),
                            ("yellow", [0.55, 0.1, 0.05, 0.6], mujoco.mjtGeom.mjGEOM_CYLINDER, [0.085, 0.002])]:
    xy = kin.tip(planner.release[c])[0][:2]  # 入れ物の上で開く姿勢のときの先端の真下
    spec.worldbody.add_geom(type=geom, size=size, pos=[*xy, table_z + 0.002], rgba=rgba, **VISUAL)
COLORS = {"green": [0.2, 0.8, 0.2, 1], "yellow": [1.0, 0.85, 0.1, 1]}
start = np.array([*sponge_xy, table_z + SPONGE[2]])
sp = spec.worldbody.add_body(name="sponge", mocap=True, pos=start)
sp.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=SPONGE, rgba=COLORS[color], **VISUAL)
mk = spec.worldbody.add_body(name="target", mocap=True, pos=target)
mk.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.006, 0, 0], rgba=[1, 0, 0, 0.8], **VISUAL)
model = spec.compile()
data = mujoco.MjData(model)
qadr = [model.jnt_qposadr[model.joint(n).id] for n in JOINTS]  # 物体を足したモデルでの関節の位置

p_g, R_g = kin.tip(traj[marks["grasp_close"]])
offset = R_g.T @ (start - p_g)
drop = None


def set_frame(i):
    global drop
    data.qpos[qadr] = kin.to_qpos(traj[i])
    mujoco.mj_forward(model, data)
    s = data.site("gripperframe")
    R = s.xmat.reshape(3, 3)
    if grabbed and marks["grasp_close"] <= i < marks["release"]:
        data.mocap_pos[0] = s.xpos + R @ offset
        mujoco.mju_mat2Quat(data.mocap_quat[0], (R @ R_g.T).flatten())
    elif grabbed and i >= marks["release"]:  # 放したら真下（入れ物の底）に置く
        if drop is None:
            drop = (s.xpos + R @ offset)[:2]
        data.mocap_pos[0] = [*drop, table_z + 0.004 + SPONGE[2]]
        data.mocap_quat[0] = [1, 0, 0, 0]
    else:
        data.mocap_pos[0] = start
        data.mocap_quat[0] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)


if args.video:
    import imageio

    Path(args.video).parent.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = (float(x) for x in args.camera.split(","))
    cam.lookat[:] = [0.2, 0, 0.03]
    with imageio.get_writer(args.video, fps=30, codec="libx264", quality=8) as w:
        for i in range(len(traj)):
            set_frame(i)
            renderer.update_scene(data, cam)
            w.append_data(renderer.render())
    print(f"動画を保存：{args.video}（{len(traj) / 30:.1f} 秒）")
    raise SystemExit

import mujoco.viewer  # noqa: E402

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        drop = None
        for i in range(len(traj)):
            if not viewer.is_running():
                break
            t = time.time()
            set_frame(i)
            viewer.sync()
            time.sleep(max(0, 1 / 30 - (time.time() - t)))
        time.sleep(1.0)
