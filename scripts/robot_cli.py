"""robot_server.py に命令を 1 つ送り、結果（JSON）を表示する。LLM（Claude Code の Fable など）が Bash から呼ぶ。
LeRobot を読み込まないので、venv なしの python3 でも動く。

  python3 scripts/robot_cli.py look              カメラを撮る（格子を描いた画像のパスと、見つけたスポンジの位置 cm）
  python3 scripts/robot_cli.py state             関節角・手先の位置 cm・グリッパーの値
  python3 scripts/robot_cli.py move_to X Y Z     手先を (X, Y, Z) cm へ
  python3 scripts/robot_cli.py grip open|close   グリッパーを開く・閉じる（閉じたら、つかめたかを返す）
  python3 scripts/robot_cli.py pick X Y          (X, Y) のスポンジをつかんで持ち上げる
  python3 scripts/robot_cli.py place box|bowl    箱・お椀の上で放す
  python3 scripts/robot_cli.py rest              開始の姿勢へ
  python3 scripts/robot_cli.py record start|stop 録画を始める・止めて保存する
  python3 scripts/robot_cli.py quit              開始の姿勢へ戻って、サーバーを終える（録画中なら保存する）

座標（cm）：X＝ロボットの前方（肩の回転軸から）、Y＝ロボットから見て左がプラス、Z＝つかむ高さから上
"""

import json
import socket
import sys

ADDR = ("127.0.0.1", 8765)

if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    print(__doc__)
    sys.exit(0)
try:
    with socket.create_connection(ADDR, timeout=120) as s:
        s.sendall((json.dumps({"cmd": sys.argv[1], "args": sys.argv[2:]}) + "\n").encode())
        res = json.loads(s.makefile(encoding="utf-8").readline())
except ConnectionRefusedError:
    print("サーバーが動いていない。別の端末で scripts/robot_server.sh を起動する")
    sys.exit(2)
print(json.dumps(res, ensure_ascii=False, indent=1))
sys.exit(0 if res.get("ok") else 1)
