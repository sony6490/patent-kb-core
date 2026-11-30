"""混合检索 (SQLite FTS5 + BGE-small 向量语义 RRF 融合) 集成测试。"""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

from patentkb import config, db, fts, indexer
from patentkb.main import app


class TestHybridSearch(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.kb_dir = Path(self.tmp_dir) / "kb"
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        self.cfg_file = Path(self.tmp_dir) / "config.json"

        self.orig_env = os.environ.get("PATENTKB_CONFIG")
        os.environ["PATENTKB_CONFIG"] = str(self.cfg_file)

        cfg = config.load_config()
        cfg["kb_path"] = str(self.kb_dir.resolve())
        cfg["embedding"]["model_dir"] = r"D:\patent-models\bge-small-zh-v1.5"
        cfg["embedding"]["enabled"] = True
        config.save_config(cfg)

        db.reset()
        db.init(str(self.kb_dir.resolve()))
        self.client = TestClient(app)

        # 准备三篇测试文档：
        # Doc 1: 包含关键词「无线充电」与「线圈对位」
        (self.kb_dir / "doc1_wireless.txt").write_text(
            "本发明涉及一种无线充电发射端的线圈对位装置与磁耦合补偿结构。", encoding="utf-8"
        )
        # Doc 2: 不含「无线充电」四字，但包含强语义相关的「感应式非接触供电与电磁互感」
        (self.kb_dir / "doc2_inductive.txt").write_text(
            "本发明提供一种感应式非接触供电系统，通过初级与次级电磁互感实现高效能量传输。", encoding="utf-8"
        )
        # Doc 3: 完全无关文档
        (self.kb_dir / "doc3_fruit.txt").write_text(
            "本实用新型公开了一种新鲜苹果与香蕉的低温冷藏保鲜箱。", encoding="utf-8"
        )

    def tearDown(self):
        db.reset()
        if self.orig_env is not None:
            os.environ["PATENTKB_CONFIG"] = self.orig_env
        else:
            os.environ.pop("PATENTKB_CONFIG", None)
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_indexing_generates_embeddings(self):
        """扫描索引时应自动为文档切片计算并写入 chunk_embeddings。"""
        report = indexer.scan(str(self.kb_dir.resolve()), full=True)
        self.assertEqual(report["added"], 3)

        # 检查数据库中的向量总数
        count = db.count_embeddings()
        self.assertGreaterEqual(count, 3)

        status = indexer.index_status()
        self.assertEqual(status["embeddings"], count)

    def test_hybrid_search_rrf_and_badges(self):
        """测试 FTS5 + 向量语义 RRF 混合检索与命中分类徽章。"""
        indexer.scan(str(self.kb_dir.resolve()), full=True)

        # 1. 纯字面与语义双重命中场景
        # 搜索「无线充电」：doc1 同时字面命中和语义命中 -> 应判定为「双重命中」
        hits = fts.hybrid_search("无线充电", limit=10)
        self.assertTrue(len(hits) >= 1)
        top = hits[0]
        self.assertIn("doc1", top["filename"])
        self.assertEqual(top["badge"], "双重命中")
        self.assertEqual(top["match_op"], "HYBRID")
        self.assertGreater(top["score"], 0)

        # 2. 向量语义召回场景 (词汇不完全重合)
        # 搜索「无线供电能量传输」：doc2 无「无线充电」，但具有语义相关性
        vec_hits = fts.vector_search("无线供电能量传输", limit=10)
        self.assertTrue(len(vec_hits) >= 1)
        found_doc2 = any("doc2" in h["filename"] for h in vec_hits)
        self.assertTrue(found_doc2, "向量语义检索应能召回感应供电文档")

    def test_api_search_modes(self):
        """测试 /api/search 接口的 hybrid、fts、vector 模式。"""
        indexer.scan(str(self.kb_dir.resolve()), full=True)

        # 默认 hybrid 模式
        res = self.client.get("/api/search?q=无线充电")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["mode"], "hybrid")
        self.assertTrue(len(data["hits"]) >= 1)
        self.assertIn("badge", data["hits"][0])

        # 显式 fts 模式
        res_fts = self.client.get("/api/search?q=无线充电&mode=fts")
        self.assertEqual(res_fts.status_code, 200)
        self.assertEqual(res_fts.json()["mode"], "fts")

        # 显式 vector 模式
        res_vec = self.client.get("/api/search?q=感应能量传输&mode=vector")
        self.assertEqual(res_vec.status_code, 200)
        self.assertEqual(res_vec.json()["mode"], "vector")

    def test_backfill_embeddings_endpoint(self):
        """测试 /api/admin/index/backfill-embeddings 接口。"""
        indexer.scan(str(self.kb_dir.resolve()), full=True)

        # 手动清空向量表，模拟老库或之前未开启向量的情况
        db.x("DELETE FROM chunk_embeddings")
        self.assertEqual(db.count_embeddings(), 0)

        # 调用补齐接口
        res = self.client.post("/api/admin/index/backfill-embeddings")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertGreaterEqual(data["backfilled"], 3)
        self.assertEqual(data["total_embeddings"], data["backfilled"])
