"""robot_mcp.py と同じ MCP サーバーを、公式の mcp ライブラリ（2.x の MCPServer）で書いたもの。

JSON-RPC の受け答えと、ツールの引数の型（inputSchema）はライブラリに任せる。
ツールの説明・サーバーの自動起動・robot_server.py への送信・返す画像の一覧は、robot_mcp_common.py（robot_mcp.py と共通）を使う。
LeRobot の venv（mcp 2.3.0 を入れた）の python で動かす：
  ~/work/robo/lerobot/.venv/bin/python scripts/robot_mcp_sdk.py
"""

import json
import sys
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

sys.path.insert(0, str(Path(__file__).parent))
import robot_mcp_common as base  # noqa: E402

mcp = MCPServer("so101-robot", instructions=base.INSTRUCTIONS)

X = Annotated[float, Field(description=base.XY["X"]["description"])]
Y = Annotated[float, Field(description=base.XY["Y"]["description"])]
Z = Annotated[float, Field(description="つかむ高さから上 cm（マイナスにしない）")]


def run(cmd, *args):
    """robot_server.py に送り、JSON の文と画像を返す。失敗したら ToolError（LLM にはエラーとして返る）"""
    try:
        res = base.call_robot(cmd, list(args))
    except OSError as e:
        raise ToolError(f"ロボットのサーバーとの通信に失敗した：{e}")
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if not res.get("ok"):
        raise ToolError(text)
    out = [text]
    for label, path in base.images_of(res):
        out += [f"{label}：{path}", Image(path=path)]
    return out


def tool(fn):
    """関数名と同じ名前のツールとして登録する。説明は robot_mcp_common.py のものを使う"""
    return mcp.tool(description=base.BY_NAME[fn.__name__]["description"], structured_output=False)(fn)


@tool
def look():
    return run("look")


@tool
def state():
    return run("state")


@tool
def move_to(X: X, Y: Y, Z: Z):
    return run("move_to", X, Y, Z)


@tool
def grip(how: Literal["open", "close"]):
    return run("grip", how)


@tool
def pick(X: X, Y: Y):
    return run("pick", X, Y)


@tool
def place(container: Annotated[Literal["box", "bowl"], Field(description="box（白い箱）か bowl（赤いお椀）")]):
    return run("place", container)


@tool
def rest():
    return run("rest")


@tool
def record(how: Literal["start", "stop"]):
    return run("record", how)


@tool
def quit():
    return run("quit")


if __name__ == "__main__":
    mcp.run()  # stdio
