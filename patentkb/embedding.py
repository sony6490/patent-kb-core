"""本地轻量级向量嵌入推理 (BGE-small-zh ONNX + tokenizers).

零 PyTorch/CUDA 重依赖，基于 onnxruntime + tokenizers + numpy 实现毫秒级语义向量编码。
模型文件统一存放在 D 盘目录 (如 D:\\patent-models\\bge-small-zh-v1.5)。
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from . import config

logger = logging.getLogger(__name__)

# BGE 模型检索 Query 推荐前缀指令
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
VECTOR_DIM = 512

_embedder_instance: LocalEmbedding | None = None
_instance_lock = threading.Lock()


class LocalEmbedding:
    """本地 ONNX 向量编码器。"""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else self._resolve_model_dir()
        self._tokenizer: Any = None
        self._session: Any = None
        self._lock = threading.Lock()
        self._available: bool | None = None

    @staticmethod
    def _resolve_model_dir() -> Path:
        cfg = config.load_config()
        emb_cfg = cfg.get("embedding", {})
        dir_str = emb_cfg.get("model_dir", "") or r"D:\patent-models\bge-small-zh-v1.5"
        return Path(dir_str)

    def is_available(self) -> bool:
        """检查模型文件与运行库依赖是否就绪。"""
        if self._available is not None:
            return self._available
        try:
            model_file = self.model_dir / "model.onnx"
            tok_file = self.model_dir / "tokenizer.json"
            if not model_file.is_file() or not tok_file.is_file():
                self._available = False
                return False

            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401

            self._available = True
            return True
        except Exception as e:
            logger.warning("LocalEmbedding unavailable: %s", e)
            self._available = False
            return False

    def _ensure_loaded(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return
        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return
            if not self.is_available():
                raise RuntimeError(
                    f"向量模型未就绪或文件缺失: {self.model_dir} (需包含 model.onnx 和 tokenizer.json)"
                )
            import onnxruntime as ort
            import tokenizers

            tok_file = str(self.model_dir / "tokenizer.json")
            model_file = str(self.model_dir / "model.onnx")

            tok = tokenizers.Tokenizer.from_file(tok_file)
            tok.enable_truncation(max_length=512)
            tok.enable_padding(pad_id=0, pad_token="[PAD]")
            self._tokenizer = tok

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(model_file, sess_options=opts, providers=["CPUExecutionProvider"])

    def encode(self, text: str, is_query: bool = False) -> np.ndarray:
        """编码单条文本为 512 维 L2 归一化向量。"""
        vecs = self.encode_batch([text], is_query=is_query)
        return vecs[0]

    def encode_batch(self, texts: list[str], is_query: bool = False, batch_size: int = 32) -> np.ndarray:
        """批量编码文本列表为 (N, 512) 维 L2 归一化矩阵。"""
        if not texts:
            return np.empty((0, VECTOR_DIM), dtype=np.float32)

        self._ensure_loaded()
        processed_texts: list[str] = []
        for t in texts:
            t = (t or "").strip()
            if not t:
                t = "[空]"
            if is_query:
                processed_texts.append(QUERY_PREFIX + t)
            else:
                processed_texts.append(t)

        all_embs: list[np.ndarray] = []
        for i in range(0, len(processed_texts), batch_size):
            chunk_texts = processed_texts[i : i + batch_size]
            encs = self._tokenizer.encode_batch(chunk_texts)
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            token_type_ids = np.array([e.type_ids for e in encs], dtype=np.int64)

            feed = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            }
            outputs = self._session.run(None, feed)
            last_hidden_state = outputs[0]  # shape: (B, seq_len, 512)
            cls_emb = last_hidden_state[:, 0, :].astype(np.float32)

            norms = np.linalg.norm(cls_emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            norm_emb = cls_emb / norms
            all_embs.append(norm_emb)

        return np.vstack(all_embs)


def get_embedder() -> LocalEmbedding:
    """获取单例向量编码器。"""
    global _embedder_instance
    if _embedder_instance is None:
        with _instance_lock:
            if _embedder_instance is None:
                _embedder_instance = LocalEmbedding()
    return _embedder_instance


def is_embedding_enabled() -> bool:
    """检查配置中是否启用了向量嵌入，且模型就绪。"""
    cfg = config.load_config()
    emb_cfg = cfg.get("embedding", {})
    if not emb_cfg.get("enabled", True):
        return False
    return get_embedder().is_available()


def vector_to_blob(vec: np.ndarray) -> bytes:
    """将 numpy 向量序列化为 SQLite BLOB 字节串 (float32)。"""
    return vec.astype(np.float32).tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    """将 SQLite BLOB 还原为 float32 numpy 数组。"""
    return np.frombuffer(blob, dtype=np.float32)
