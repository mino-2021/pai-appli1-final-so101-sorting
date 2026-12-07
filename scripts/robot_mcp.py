"""robot_server.py の命令を、MCP のツールとして LLM に渡す（stdio の MCP サーバー）。

robot_cli.py と同じく、TCP で robot_server.py に命令を 1 つずつ送るだけで、ロボットには直接つながない。
robot_cli.py との違い：
- Bash を通さないので、命令ごとの許可の確認が要らず、Claude Desktop など Bash のないところからも使える。
- look と pick が返す画像を、パスではなく画像そのものとして LLM に渡す（LLM が Read で開かなくてよい）。

標準ライブラリだけで書いた（pip で mcp を入れなくてよい）。MCP の stdio は、1 行に 1 つの JSON-RPC 2.0。
ツールの説明・送信・自動起動は robot_mcp_common.py（mcp ライブラリ版の robot_mcp_sdk.py と共通）。
サーバー（robot_server.sh）が動いていなければ、最初の命令のときに裏で起動する（出力は outputs/llm_robot/server.log）。
自分で端末から起動しておいてもよい。
"""

import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from robot_mcp_common import BY_NAME, INSTRUCTIONS, TOOLS, call_robot, images_of  # noqa: E402

# 対応しているプロトコルの版（古い順）。initialize で始める版で、今のツール（文と画像を返すだけ）はどれでも同じに動く。
# クライアントが送ってきた版がこの中にあればそれを、なければいちばん新しい版を返す（MCP の仕様の決まり）。
# 前は送ってきた版をそのまま返していて、知らない版にも「対応している」と答えていた（2026-12-07）。
# 2026-07-28 以降の、initialize を使わない版には対応していない（mcp ライブラリ 2.3.0 の一覧で確かめた）
PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")


def run_tool(name, arguments):
    t = BY_NAME.get(name)
    if t is None:
        return dict(content=[dict(type="text", text=f"ツールは {', '.join(BY_NAME)} のどれか")], isError=True)
    missing = [a for a in t["args"] if a not in arguments]
    if missing:
        return dict(content=[dict(type="text", text=f"引数が足りない：{', '.join(missing)}")], isError=True)
    res = call_robot(name, [arguments[a] for a in t["args"]])
    content = [dict(type="text", text=json.dumps(res, ensure_ascii=False, indent=1))]
    for label, path in images_of(res):
        content += [dict(type="text", text=f"{label}：{path}"),
                    dict(type="image", data=base64.b64encode(Path(path).read_bytes()).decode(), mimeType="image/jpeg")]
    return dict(content=content, isError=not res.get("ok"))



def handle(msg):
    method, params = msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        asked = params.get("protocolVersion")
        return dict(protocolVersion=asked if asked in PROTOCOLS else PROTOCOLS[-1], capabilities={"tools": {}},
                    serverInfo={"name": "so101-robot", "version": "1.0"}, instructions=INSTRUCTIONS)
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [dict(name=t["name"], description=t["description"],
                               inputSchema={"type": "object", "properties": t["schema"], "required": t["args"]})
                          for t in TOOLS]}
    if method == "tools/call":
        return run_tool(params.get("name"), params.get("arguments") or {})
    raise LookupError(method)


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        if "id" not in msg:  # 通知（notifications/initialized など）には返事をしない
            continue
        try:
            out = dict(jsonrpc="2.0", id=msg["id"], result=handle(msg))
        except OSError as e:  # サーバーとの通信が切れたなど。MCP ごと落ちないように、ツールのエラーとして返す
            out = dict(jsonrpc="2.0", id=msg["id"],
                       result=dict(content=[dict(type="text", text=f"ロボットのサーバーとの通信に失敗した：{e}")], isError=True))
        except LookupError:
            out = dict(jsonrpc="2.0", id=msg["id"], error=dict(code=-32601, message=f"知らないメソッド：{msg.get('method')}"))
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
