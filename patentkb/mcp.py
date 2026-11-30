"""patent-kb MCP (Model Context Protocol) Server.
提供标准 MCP 协议接口（stdio JSON-RPC 2.0），
让 Cursor、Claude Desktop、Antigravity、VS Code 等 AI 客户端
能直接把本地专利知识库作为外部检索工具调用。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_SERVER_URL = "http://127.0.0.1:8322"


class PatentKbClient:
    """与 patent-kb HTTP 后端通信的轻量客户端。"""

    def __init__(self, base_url: str = DEFAULT_SERVER_URL, token: str = ""):
        self.base_url = base_url.rstrip("/")
        self.token = token.strip()

    def _request(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/api{path}"
        if params:
            qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None and v != ""})
            if qs:
                url = f"{url}?{qs}"

        req = urllib.request.Request(url)
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("User-Agent", "patent-kb-mcp/0.1.0")

        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read().decode("utf-8")
                return json.loads(data)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            try:
                msg = json.loads(err_body).get("detail", str(e))
            except Exception:
                msg = err_body or str(e)
            raise RuntimeError(f"知识库服务响应错误 (HTTP {e.code}): {msg}")
        except urllib.error.URLError as e:
            raise RuntimeError(f"无法连接到知识库服务 ({self.base_url})，请检查知识库是否已启动：{e.reason}")
        except Exception as e:
            raise RuntimeError(f"知识库请求失败: {e}")

    def search(self, query: str, limit: int = 10, path: str = "") -> dict[str, Any]:
        return self._request("/search", {"q": query, "limit": limit, "path": path})

    def get_file_chunks(self, file_id: int) -> dict[str, Any]:
        return self._request("/file/chunks", {"file_id": file_id})

    def browse(self, path: str = "") -> dict[str, Any]:
        return self._request("/browse", {"path": path})

    def status(self) -> dict[str, Any]:
        return self._request("/admin/index/status")


# ---------- MCP 工具定义 ----------

TOOLS = [
    {
        "name": "search_patents",
        "description": "在专利项目经验知识库中检索专利文件、交底书、说明书、权利要求与技术研判结论。返回高相关度的文件列表、得分与高亮命中文段摘要。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词或技术特征描述（如：'无线充电 谐振线圈'、'天线阻抗匹配'）",
                },
                "limit": {
                    "type": "integer",
                    "description": "最多返回条目数（默认 10，最大 50）",
                    "default": 10,
                },
                "path": {
                    "type": "string",
                    "description": "可选：限定在某个子目录分类内搜索（如 'SAG' 或 '01-通信方案'）",
                    "default": "",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_patent_document",
        "description": "按 file_id 读取某份专利文件的完整正文或所有切片内容，用于深度研判、特征比对或全文核查。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "integer",
                    "description": "专利文件 ID（通常来自 search_patents 搜索结果中的 file_id）",
                },
                "max_chunks": {
                    "type": "integer",
                    "description": "读取的最大切片数量（默认 30，避免单次返回过长）",
                    "default": 30,
                },
            },
            "required": ["file_id"],
        },
    },
    {
        "name": "browse_patent_directory",
        "description": "浏览专利知识库的文件目录树结构，列出指定路径下的子目录和专利文件，便于宏观了解知识库布局。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对知识库根目录的路径（留空表示根目录）",
                    "default": "",
                }
            },
        },
    },
    {
        "name": "get_patent_kb_status",
        "description": "获取当前专利知识库的运行状态与索引统计（已索引文件总数、成功数、失败数、最后扫描时间等）。",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


def execute_tool(client: PatentKbClient, name: str, args: dict[str, Any]) -> str:
    """执行具体的 MCP 工具调用并返回文本结果。"""
    if name == "search_patents":
        query = str(args.get("query", "")).strip()
        if not query:
            return "错误：query 不能为空"
        limit = min(max(int(args.get("limit", 10)), 1), 50)
        path = str(args.get("path", "")).strip()

        data = client.search(query, limit=limit, path=path)
        hits = data.get("hits", [])
        if not hits:
            return f"在知识库中未找到关于「{query}」的匹配专利文档。"

        out = [f"### 专利知识库检索结果（共匹配 {len(hits)} 条，关键词：{query}）\n"]
        for i, h in enumerate(hits, 1):
            score = round(float(h.get("score", 0)), 4)
            rel_path = h.get("rel_path", "未知文件")
            file_id = h.get("file_id", 0)
            badge = h.get("badge", "")
            badge_tag = f"【{badge}】" if badge else ""
            snippet = h.get("snippet", "").replace("<mark>", "**").replace("</mark>", "**")
            out.append(f"{i}. {badge_tag}**[{file_id}] {rel_path}** (得分: {score})")
            if snippet:
                out.append(f"   > 摘要切片: {snippet}")
            out.append("")
        out.append("提示：可使用 `get_patent_document(file_id=...)` 查看某篇文件的详细切片与正文内容。")
        return "\n".join(out)

    elif name == "get_patent_document":
        file_id = int(args.get("file_id", 0))
        if not file_id:
            return "错误：必须提供有效的 file_id"
        max_chunks = int(args.get("max_chunks", 30))

        data = client.get_file_chunks(file_id)
        chunks = data.get("chunks", [])
        if not chunks:
            return f"文件 ID {file_id} 不存在或尚未解析出文本切片。"

        file_meta = data.get("file", {})
        file_path = file_meta.get("rel_path") or (chunks[0].get("rel_path") if chunks else "") or f"file_id_{file_id}"
        out = [f"### 专利文件详情：{file_path} (ID: {file_id}，总切片: {len(chunks)})\n"]
        for c in chunks[:max_chunks]:
            c_idx = c.get("chunk_index", 0)
            txt = (c.get("content") or c.get("chunk_text") or "").strip()
            out.append(f"--- [片段 #{c_idx}] ---")
            out.append(txt)
            out.append("")
        if len(chunks) > max_chunks:
            out.append(f"... (已截断显示前 {max_chunks} 个切片，其余 {len(chunks)-max_chunks} 个切片已省略)")
        return "\n".join(out)

    elif name == "browse_patent_directory":
        path = str(args.get("path", "")).strip()
        data = client.browse(path)
        dirs = data.get("dirs", [])
        files = data.get("files", [])

        cur_disp = path if path else "根目录 /"
        out = [f"### 知识库目录浏览：{cur_disp}\n"]
        if dirs:
            out.append("**📁 子文件夹：**")
            for d in dirs:
                out.append(f"  - 📁 {d}")
            out.append("")
        if files:
            out.append("**📄 文件列表：**")
            for f in files:
                out.append(f"  - 📄 {f}")
            out.append("")
        if not dirs and not files:
            out.append("（该文件夹为空）")
        return "\n".join(out)

    elif name == "get_patent_kb_status":
        data = client.status()
        total = data.get("total", 0)
        ok = data.get("ok", 0)
        failed = data.get("failed", 0)
        skipped = data.get("skipped", 0)
        last_scan = data.get("last_scan_at", "无")
        return (
            f"### 专利知识库系统状态\n"
            f"- 服务地址: {client.base_url}\n"
            f"- 索引文件总计: {total:,} 件\n"
            f"- 成功入库: {ok:,} 件\n"
            f"- 失败文件: {failed:,} 件\n"
            f"- 跳过/未变: {skipped:,} 件\n"
            f"- 最近索引更新时间: {last_scan}\n"
        )

    else:
        raise ValueError(f"未知工具: {name}")


# ---------- 标准 JSON-RPC 2.0 stdio 服务端循环 ----------

def configure_stdio_utf8():
    """Windows 下确保 stdio 强制使用 UTF-8，避免中文参数或返回发生 GBK 乱码 / surrogate 异常。"""
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def run_stdio_server(client: PatentKbClient):
    """运行 MCP stdio 协议监听循环。"""
    configure_stdio_utf8()
    sys.stderr.write(f"[patent-kb-mcp] 服务已启动，连接后端: {client.base_url}\n")
    sys.stderr.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            sys.stderr.write(f"[patent-kb-mcp] JSON 解析失败: {e}\n")
            continue

        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        # 1. 协议握手初始化
        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "patent-kb-mcp",
                        "version": "0.1.0",
                    },
                },
            }
            _send_json(resp)

        # 2. 初始化确认通知（Notification，无返回值）
        elif method == "notifications/initialized":
            pass

        # 3. 探活 ping
        elif method == "ping":
            _send_json({"jsonrpc": "2.0", "id": req_id, "result": {}})

        # 4. 列出可用工具
        elif method == "tools/list":
            _send_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOLS},
            })

        # 5. 调用工具
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                res_text = execute_tool(client, tool_name, tool_args)
                _send_json({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": res_text}],
                        "isError": False,
                    },
                })
            except Exception as e:
                _send_json({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"执行错误: {e}"}],
                        "isError": True,
                    },
                })

        # 6. 未知方法
        else:
            if req_id is not None:
                _send_json({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                })


def _send_json(obj: dict[str, Any]):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    configure_stdio_utf8()
    parser = argparse.ArgumentParser(description="patent-kb Model Context Protocol (MCP) Server")
    parser.add_argument("--url", default=os.environ.get("PATENTKB_URL", DEFAULT_SERVER_URL),
                        help="patent-kb 服务地址 (默认: http://127.0.0.1:8322 或环境变量 PATENTKB_URL)")
    parser.add_argument("--token", default=os.environ.get("PATENTKB_TOKEN", ""),
                        help="访问鉴权 Token (可选，环境变量 PATENTKB_TOKEN)")
    args = parser.parse_args()

    client = PatentKbClient(base_url=args.url, token=args.token)
    run_stdio_server(client)


if __name__ == "__main__":
    main()
