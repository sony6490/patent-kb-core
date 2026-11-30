import json
import unittest
from unittest.mock import MagicMock
from patentkb import mcp

class TestMcpServer(unittest.TestCase):
    def setUp(self):
        self.mock_client = MagicMock(spec=mcp.PatentKbClient)
        self.mock_client.base_url = "http://127.0.0.1:8322"

    def test_mcp_tools_list_schema(self):
        tool_names = [t["name"] for t in mcp.TOOLS]
        self.assertIn("search_patents", tool_names)
        self.assertIn("get_patent_document", tool_names)
        self.assertIn("browse_patent_directory", tool_names)
        self.assertIn("get_patent_kb_status", tool_names)
        for t in mcp.TOOLS:
            self.assertIn("inputSchema", t)
            self.assertEqual(t["inputSchema"]["type"], "object")

    def test_execute_search_patents(self):
        self.mock_client.search.return_value = {
            "hits": [
                {
                    "file_id": 101,
                    "rel_path": "SAG/01-无线充电线圈.docx",
                    "score": 12.5,
                    "snippet": "针对<mark>谐振线圈</mark>的对位补偿装置",
                }
            ]
        }
        res = mcp.execute_tool(self.mock_client, "search_patents", {"query": "谐振线圈"})
        self.assertIn("专利知识库检索结果", res)
        self.assertIn("01-无线充电线圈.docx", res)
        self.assertIn("针对**谐振线圈**的对位补偿装置", res)

    def test_execute_get_patent_document(self):
        # 1. 真实后端格式：通过 content 提供切片正文，通过 file 提供 rel_path
        self.mock_client.get_file_chunks.return_value = {
            "file": {
                "id": 101,
                "rel_path": "SAG/01-无线充电线圈.docx",
                "filename": "01-无线充电线圈.docx",
                "ext": ".docx",
            },
            "chunks": [
                {
                    "id": 1,
                    "chunk_index": 0,
                    "content": "第一部分：本发明涉及一种用于电动汽车的无线充电对准结构...",
                    "anchor": {"type": "p", "n": 1},
                }
            ],
        }
        res = mcp.execute_tool(self.mock_client, "get_patent_document", {"file_id": 101})
        self.assertIn("专利文件详情：SAG/01-无线充电线圈.docx", res)
        self.assertIn("片段 #0", res)
        self.assertIn("电动汽车的无线充电对准结构", res)

        # 2. 兼容测试：若历史格式提供 chunk_text 也应能正常读取
        self.mock_client.get_file_chunks.return_value = {
            "chunks": [
                {
                    "chunk_index": 1,
                    "chunk_text": "第二部分：线圈对位电磁补偿电路说明...",
                }
            ]
        }
        res_compat = mcp.execute_tool(self.mock_client, "get_patent_document", {"file_id": 101})
        self.assertIn("片段 #1", res_compat)
        self.assertIn("线圈对位电磁补偿电路说明", res_compat)

    def test_configure_stdio_utf8(self):
        # 验证调用不会抛出异常
        mcp.configure_stdio_utf8()

    def test_execute_browse_and_status(self):
        self.mock_client.browse.return_value = {
            "dirs": ["01-方案", "02-实验"],
            "files": ["交底书.docx"],
        }
        res_b = mcp.execute_tool(self.mock_client, "browse_patent_directory", {"path": ""})
        self.assertIn("01-方案", res_b)
        self.assertIn("交底书.docx", res_b)

        self.mock_client.status.return_value = {
            "total": 5858,
            "ok": 3846,
            "failed": 6,
            "skipped": 2006,
            "last_scan_at": "2026-11-29 20:00:00",
        }
        res_s = mcp.execute_tool(self.mock_client, "get_patent_kb_status", {})
        self.assertIn("5,858 件", res_s)
        self.assertIn("3,846 件", res_s)

if __name__ == "__main__":
    unittest.main()
