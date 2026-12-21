"""D3：混合检索——关键词（bigram）+ 向量（bge-small-zh-v1.5）+ RRF 融合。

为什么要两路：
    关键词路  字面重合，口语/错别字/同义说法直接得 0 分（基线 3 条失败全是这个）
    向量路    看语义，"东西不行了咋整" 和 "质量问题退换货" 向量近，但阈值难定、偶尔把不相关段落拉进来
    两路各排各的名次，再用 RRF 把名次合成一个分数：
        rrf(d) = Σ 1 / (k + rank_i(d))，k=60（经典取值，压一压头部名次的绝对优势）
    好处：两路分数不在一个量纲（0~1 的 bigram 分 vs 余弦相似度），RRF 只用名次，不用归一化。

跑法：
    python hybrid_retrieval.py "东西不行了咋整"        # 看两路各自排名 + 融合结果
    python hybrid_retrieval.py "退款多久能到账" --debug
"""

import os
import sys
from pathlib import Path

import numpy as np

from stage1_retrieval import load_chunks, score as kw_score

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
# 模型缓存放在项目里，避免落在系统临时目录被清掉；HF 直连不通时走镜像
CACHE_DIR = str(Path(__file__).parent / ".fastembed_cache")
RRF_K = 60
# 向量路的“有没有相关资料”门槛：低于它视为向量路没有可用证据（只用关键词路）
VEC_MIN_SIM = 0.45

_model = None
_embed_cache = {}


def _get_model():
    global _model
    if _model is None:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed import TextEmbedding

        _model = TextEmbedding(MODEL_NAME, cache_dir=CACHE_DIR)
    return _model


def embed(texts):
    """带内存缓存的 embedding：同一段文字只算一次。"""
    todo = [t for t in texts if t not in _embed_cache]
    if todo:
        vecs = list(_get_model().embed(todo))
        for t, v in zip(todo, vecs):
            v = np.asarray(v, dtype=np.float32)
            _embed_cache[t] = v / (np.linalg.norm(v) + 1e-9)
    return [_embed_cache[t] for t in texts]


def vector_rank(query: str, chunks):
    """向量路：返回 [(余弦相似度, chunk)]，按相似度降序。"""
    qv = embed([query])[0]
    cvs = embed([c["text"] + " " + c["source"] for c in chunks])
    sims = [float(np.dot(qv, cv)) for cv in cvs]
    order = sorted(range(len(chunks)), key=lambda i: sims[i], reverse=True)
    return [(sims[i], chunks[i]) for i in order]


def keyword_rank(query: str, chunks):
    """关键词路：返回 [(bigram 分, chunk)]，按分数降序（与 stage1.retrieve 同口径）。"""
    scored = [(kw_score(query, c), c) for c in chunks]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def rrf_fuse(rankings, k: int = RRF_K):
    """把多路排名按 RRF 融合。rankings 里每一路都是 [(分数, chunk)]，已按分数降序。"""
    fused = {}
    for ranking in rankings:
        for rank, (_, c) in enumerate(ranking, 1):
            cid = c["id"]
            if cid not in fused:
                fused[cid] = [0.0, c]
            fused[cid][0] += 1.0 / (k + rank)
    out = [(s, c) for s, c in fused.values()]
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def retrieve_hybrid(query: str, top_k: int = 3, kw_min: float = 0.10, vec_min_sim: float = VEC_MIN_SIM,
                    debug: bool = False):
    """混合检索。

    每路先按自己的门槛过滤，再参与 RRF——不过滤的话，0 分的段落也会凭“排名”拿到 RRF 分，
    等于阈值形同虚设。
        关键词路：bigram 分 >= kw_min（与基线 MIN_SCORE 同口径）
        向量路  ：余弦相似度 >= vec_min_sim
    两路都空 → 返回空列表，上游走“资料里没有”的拒答分支。
    """
    chunks = load_chunks()
    kw_all = keyword_rank(query, chunks)
    vec_all = vector_rank(query, chunks)
    kw = [(s, c) for s, c in kw_all if s >= kw_min]
    vec = [(s, c) for s, c in vec_all if s >= vec_min_sim]

    rankings = [r for r in (kw, vec) if r]
    fused = rrf_fuse(rankings) if rankings else []

    if debug:
        print("[debug] 关键词路(过门槛): " + (", ".join(f"{c['id']}={s:.2f}" for s, c in kw) or "空"))
        print("[debug] 向量路  (过门槛): " + (", ".join(f"{c['id']}={s:.3f}" for s, c in vec[:5]) or "空"))
        print(f"[debug] 参与融合的路数: {len(rankings)}")
    return fused[:top_k]


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "东西不行了咋整"
    debug = "--debug" in sys.argv
    print(f"问题：{query}\n" + "=" * 60)
    for i, (s, c) in enumerate(retrieve_hybrid(query, debug=debug), 1):
        print(f"\n[第 {i} 名] RRF {s:.4f}  来源 {c['id']}")
        print(f"  {c['text'][:90]}...")


if __name__ == "__main__":
    main()
