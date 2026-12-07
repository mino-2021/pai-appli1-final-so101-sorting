"""MCP サーバー 2 版（robot_mcp.py：標準ライブラリだけ、robot_mcp_sdk.py：mcp ライブラリ）で共通の部分。

ツールの説明・MCP サーバーの説明（INSTRUCTIONS）・robot_server.py への送信・サーバーの自動起動・返す画像の一覧。
説明を直すときは、ここだけ直せば両方に効く。標準ライブラリだけで書く（robot_mcp.py を venv なしの python3 で動かすため）。
"""

import json
import os
import socket
import subprocess
import time
from pathlib import Path

ADDR = ("127.0.0.1", 8765)
ROOT = Path(__file__).resolve().parent.parent
VENV = Path(os.environ.get("LEROBOT_VENV", Path.home() / "work/robo/lerobot/.venv"))  # robot_server.sh が使う LeRobot の venv
LOG = ROOT / "outputs/llm_robot/server.log"  # 自動で起動したサーバーの出力
SERVER_ARGS = os.environ.get("ROBOT_SERVER_ARGS", "").split()  # 自動で起動するときの引数（例："--slow 2"、"--no-robot"）
XY = {"X": {"type": "number", "description": "ロボットの前方 cm（肩の回転軸から）"},
      "Y": {"type": "number", "description": "ロボットから見て左がプラス cm"}}
TOOLS = [
    dict(name="look", args=[], schema={},
         description="前方・手首カメラを撮る。前方の画像には 5cm ごとの格子と座標が描いてある（画像も返す）。"
                     "色で見つけたスポンジの位置 (X, Y) cm と、入れ物の中か（in_container）を返す。"
                     "color が green_or_yellow のものは色で見分けられなかったので、画像で確かめる。"
                     "格子は台の高さでだけ正しい。台より高いところ（お椀の縁、入れ物の中のもの）は、画像の上で手前にずれて見えるので、"
                     "格子から読んだ位置もずれる。"
                     "containers は place で放すときの手先の真下で、入れ物の中心ではない。"
                     "in_container のものはつかまない（位置がずれ、pick も断る）。"
                     "お椀の中の黄色は淡く写り、色で見つからないことが多いので、入ったかは画像で確かめる。"
                     "紫の線は画像で見つけたお椀の輪郭で、中のスポンジに隠れた部分は欠けることがある。"
                     "入れたか確かめるときは、先に rest してから look する（アームが入れ物を隠す）。"),
    dict(name="state", args=[], schema={}, description="関節角・手先の位置 cm・グリッパーの値"),
    dict(name="move_to", args=["X", "Y", "Z"],
         schema=XY | {"Z": {"type": "number", "description": "つかむ高さから上 cm（マイナスにしない）"}},
         description="手先を (X, Y, Z) cm へ動かす。横に 3cm 以上動くときは、運ぶ高さ（13cm）まで上げてから回り、下ろす。"
                     "動かしてよい範囲：肩の軸から 9.8〜32 cm、向き −78〜+110 度、Z −1〜20 cm"),
    dict(name="grip", args=["how"],
         schema={"how": {"type": "string", "enum": ["open", "close"], "description": "open か close"}},
         description="グリッパーを開く・閉じる。閉じたら、つかめたか（holding）を返す"),
    dict(name="pick", args=["X", "Y"], schema=XY,
         description="(X, Y) cm のスポンジをつかむ：上で待つ → 下げる → 閉じる → 運ぶ高さへ上げる。"
                     "holding と、持ち上げた後の手首カメラの画像を返す。グリッパーの間にスポンジが写っていなければ、つかめていない"
                     "（holding と画像が食い違ったら画像を優先）。入れ物の中と、お椀の縁のすぐそばは断る"),
    dict(name="place", args=["container"],
         schema={"container": {"type": "string", "enum": ["box", "bowl"], "description": "box（白い箱）か bowl（赤いお椀）"}},
         description="運ぶ高さのまま入れ物の上へ回り、下げて放し、上へ戻る"),
    dict(name="rest", args=[], schema={}, description="開始の姿勢へ戻る"),
    dict(name="record", args=["how"],
         schema={"how": {"type": "string", "enum": ["start", "stop"], "description": "start か stop"}},
         description="録画を始める・止めて保存する（前方・手首カメラを横に並べた MP4）。"
                     "頼まれた作業ごとに、最初の命令の前に start、最後の rest の後に stop する"),
    dict(name="quit", args=[], schema={},
         description="開始の姿勢へ戻り、ロボットのサーバーを終える（録画中なら保存する）。頼まれたときだけ使う"),
]
BY_NAME = {t["name"]: t for t in TOOLS}
INSTRUCTIONS = ("SO-101 ロボットアームを動かす。座標は cm（X＝前方、Y＝左がプラス、Z＝つかむ高さから上）。"
                "頼まれた作業ごとに、まず record start で録画を始め、次に look で画像（格子つき）とスポンジの位置を見る。1 回に 1 命令。エラーが返ったら理由を読んで考え直す。"
                "最後に rest してから record stop で録画を止めて保存する"
                "（途中でエラーになって終えるときも stop する）。報告には保存した動画のパスを書く。")


def send(cmd, args):
    with socket.create_connection(ADDR, timeout=180) as s:
        s.sendall((json.dumps({"cmd": cmd, "args": [str(a) for a in args]}) + "\n").encode())
        return json.loads(s.makefile(encoding="utf-8").readline())


def start_server():
    """robot_server.sh を裏で起動し、命令を受けられるまで待つ。起動を忘れても使えるように（2026-12-07）。
    MCP（Claude Code）が終わってもサーバーは残す（一緒に終わると、トルクが抜けて腕が落ちる）。止めるのは quit か Ctrl+C 相当"""
    env = os.environ | {"PATH": f"{VENV / 'bin'}:{os.environ.get('PATH', '')}", "VIRTUAL_ENV": str(VENV)}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "w") as log:
        proc = subprocess.Popen(["bash", str(ROOT / "scripts/robot_server.sh"), *SERVER_ARGS], cwd=ROOT, env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(120):  # モデルの読み込みとロボット・カメラの接続、開始の姿勢へ動くまで
        if proc.poll() is not None:
            break
        try:
            socket.create_connection(ADDR, timeout=1).close()
            return None
        except OSError:
            time.sleep(0.5)
    tail = LOG.read_text(errors="replace").strip().splitlines()[-5:]
    return "ロボットのサーバーを起動できなかった（" + LOG.name + " の最後：" + " / ".join(tail) + "）"


def call_robot(cmd, args):
    try:
        return send(cmd, args)
    except ConnectionRefusedError:
        if cmd == "quit":
            return dict(ok=True, result={"note": "サーバーは動いていない"})
        err = start_server()
        if err:
            return dict(ok=False, error=err + "。人に知らせる")
        res = send(cmd, args)
        res["server"] = "ロボットのサーバーが動いていなかったので起動した（アームは開始の姿勢へ動いた）"
        return res



def images_of(res):
    """結果に入っている画像の（説明、パス）の一覧。LLM には画像そのものを渡す"""
    r = res.get("result") or {}
    out = [("前方カメラ（格子つき）" if k == "front" else "手首カメラ", path) for k, path in (r.get("images") or {}).items()]
    if r.get("wrist_image"):
        out.append(("持ち上げた後の手首カメラ", r["wrist_image"]))
    return [(label, path) for label, path in out if Path(path).exists()]
