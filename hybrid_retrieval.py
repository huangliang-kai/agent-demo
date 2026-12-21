"""D3：混合检索——关键词(bigram) + 向量(bge-small-zh) + RRF 融合。

跑法：
    python hybrid_retrieval.py "东西不行了咋整"
    python hybrid_retrieval.py "退款多久能到账" --debug
"""
import sys
from pathlib import Path

import numpy as np

from stage1_retrieval import load_chunks, score as kw_score

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
CACHE_DIR = str(Path(__file__).parent / ".fastembed_cache")
RRF_K = 60       # RRF 的平滑常数，经典取值
VEC_MIN = 0.45   # 向量路的门槛（余弦相似度）
KW_MIN = 0.20    # 关键词路门槛：0.1x 的弱命中会在 RRF 里放大成噪声（D5 扩 30 题后定为 0.20）

_model = None
_cache = {}


def _model_instance():
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        _model = TextEmbedding(MODEL_NAME, cache_dir=CACHE_DIR)
    return _model


def embed(texts):
    """把一批文字变成单位向量（带缓存：同样的文字只算一次）。"""
    todo = [t for t in texts if t not in _cache]
    if todo:
        for t, v in zip(todo, _model_instance().embed(todo)):
            v = np.asarray(v, dtype=np.float32)
            _cache[t] = v / (np.linalg.norm(v) + 1e-9)
    return [_cache[t] for t in texts]


def vector_rank(query, chunks):
    """向量路：按余弦相似度降序返回 [(相似度, chunk)]。"""
    qv = embed([query])[0]
    cvs = embed([c["text"] + " " + c["source"] for c in chunks])
    sims = [float(np.dot(qv, cv)) for cv in cvs]
    order = sorted(range(len(chunks)), key=lambda i: sims[i], reverse=True)
    return [(sims[i], chunks[i]) for i in order]


def keyword_rank(query, chunks):
    """关键词路：按 bigram 分降序返回 [(分数, chunk)]（与 stage1.retrieve 同口径）。"""
    return sorted(((kw_score(query, c), c) for c in chunks), key=lambda x: x[0], reverse=True)


def rrf_fuse(rankings, k=RRF_K):
    """把多路排名按 RRF 融合：每路第 rank 名贡献 1/(k+rank) 分，加总后重排。"""
    fused = {}
    for ranking in rankings:
        for rank, (_, c) in enumerate(ranking, 1):
            cid = c["id"]
            if cid not in fused:
                fused[cid] = [0.0, c]
            fused[cid][0] += 1.0 / (k + rank)
    return sorted(((s, c) for s, c in fused.values()), key=lambda x: x[0], reverse=True)


def retrieve_hybrid(query, top_k=3, debug=False):
    """两路各自先过门槛，再融合；两路都空返回 []（上游走拒答分支）。"""
    chunks = load_chunks()
    kw = [(s, c) for s, c in keyword_rank(query, chunks) if s >= KW_MIN]
    vec = [(s, c) for s, c in vector_rank(query, chunks) if s >= VEC_MIN]
    if debug:
        print("[debug] 关键词路:", ", ".join(f"{c['id']}={s:.2f}" for s, c in kw) or "空")
        print("[debug] 向量路  :", ", ".join(f"{c['id']}={s:.3f}" for s, c in vec[:5]) or "空")
    rankings = [r for r in (kw, vec) if r]
    if not rankings:
        return []
    return rrf_fuse(rankings)[:top_k]


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "东西不行了咋整"
    debug = "--debug" in sys.argv
    print(f"问题：{query}\n" + "=" * 60)
    for i, (s, c) in enumerate(retrieve_hybrid(query, debug=debug), 1):
        print(f"[第 {i} 名] RRF {s:.4f}  {c['id']}  {c['text'][:60]}...")


if __name__ == "__main__":
    main()
