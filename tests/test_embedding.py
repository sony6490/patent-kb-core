"""向量嵌入 (LocalEmbedding) 单元测试。"""
import numpy as np
import pytest

from patentkb.embedding import (
    LocalEmbedding,
    blob_to_vector,
    get_embedder,
    is_embedding_enabled,
    vector_to_blob,
)


def test_embedder_availability():
    embedder = get_embedder()
    assert embedder.is_available() is True
    assert is_embedding_enabled() is True


def test_encode_single_and_blob_roundtrip():
    embedder = get_embedder()
    vec = embedder.encode("一种无线充电线圈定位装置")
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (512,)
    assert vec.dtype == np.float32
    # L2 归一化后模长应为 1.0 (容差 1e-4)
    norm = float(np.linalg.norm(vec))
    assert abs(norm - 1.0) < 1e-4

    # BLOB 序列化与反序列化
    blob = vector_to_blob(vec)
    assert len(blob) == 512 * 4  # 512 float32 = 2048 bytes
    restored = blob_to_vector(blob)
    assert np.allclose(vec, restored)


def test_encode_batch():
    embedder = get_embedder()
    texts = [
        "无线电能传输系统",
        "电机驱动控制电路",
        "一种图像目标检测与跟踪方法",
    ]
    vecs = embedder.encode_batch(texts, batch_size=2)
    assert vecs.shape == (3, 512)
    for i in range(3):
        norm = float(np.linalg.norm(vecs[i]))
        assert abs(norm - 1.0) < 1e-4


def test_semantic_similarity_contrast():
    """语义相关文本的余弦相似度必须明显高于无关文本。"""
    embedder = get_embedder()
    q_vec = embedder.encode("无线充电装置", is_query=True)
    doc_rel = embedder.encode("感应式电能传输与线圈对准结构")
    doc_unrel = embedder.encode("新鲜苹果香蕉水果烘干与保鲜技术")

    sim_rel = float(np.dot(q_vec, doc_rel))
    sim_unrel = float(np.dot(q_vec, doc_unrel))

    assert sim_rel > sim_unrel, f"相关文本相似度({sim_rel})应大于不相关({sim_unrel})"
    assert sim_rel > 0.4
