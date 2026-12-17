"""
第一步：只做检索，不调模型。

目的：让你亲眼看到"知识库问答"的第一步到底发生了什么——
     一堆 md 文件被切成一堆小段，然后按你问题的字面重合度挑出前几条。

跑法：
    python stage1_retrieval.py
    python stage1_retrieval.py "我的退款什么时候到账"

看重什么：哪一段被选中、分数多少、为什么另外几段没被选中。
"""

import re
import sys
from pathlib import Path

KB_DIR = Path(__file__).parent / "kb"
SYNONYMS = {
    "坏了": ["质量问题", "破损", "故障", "损坏"],
    "退钱": ["退款"],
    "快点": ["配送", "发货"],
}



def load_chunks():
    """把每个 md 文件按空行切成段落，每段就是一个 chunk（检索的最小单位）。

    坑：小标题（## xxx）本身也是段落。如果单独成块，它字面跟问题高度重合、
    分数虚高，但完全没信息量。所以这里把标题并到下一段开头。
    这个坑不修，你的检索会稳定地"选出正确的废话"。
    """
    chunks = []
    for f in sorted(KB_DIR.glob("*.md")):
        paras = [p.strip() for p in re.split(r"\n\s*\n", f.read_text(encoding="utf-8")) if p.strip()]
        pending = ""
        for i, para in enumerate(paras):
            lines = para.splitlines()
            if len(lines) == 1 and lines[0].startswith("#"):
                if lines[0].startswith("# "):
                    continue  # 文件大标题直接丢
                pending = lines[0].lstrip("# ").strip()  # 小标题留到下一段
                continue
            if pending:
                para = f"{pending}：{para}"
                pending = ""
            chunks.append({"id": f"{f.stem}#{i}", "source": f.stem, "text": para})
    return chunks


def clean(s: str) -> str:
    """去掉标点和空白，让"退款到账？"和"退款到账"能对上。"""
    return re.sub(r"[\s，。、；：？！“”‘’（）()\[\]【】,.!?;:\"'`~@#$%^&*+=|\\/<>_—-]", "", s)


def grams(s: str) -> set:
    """中文一个字信息量太小，用连续两个字（bigram）当特征。
    "退款到账" -> {退款, 款到, 到账}
    """
    s = clean(s)
    return {s[i : i + 2] for i in range(len(s) - 1)}

def expand(query: str):
    """把同义词也算进查询。返回 (全部词, 原问题的词数)"""
    base = grams(query)
    extra = set()
    for word, alts in SYNONYMS.items():
        if word in query:
            for a in alts:
                extra |= grams(a)
    return base | extra, len(base)




def score(query: str, chunk: dict) -> float:
    """打分 = 问题里有多少个 bigram 在这段话里出现过。0~1 之间。"""
    q, base_n = expand(query)
    if not q:
        return 0.0
    c = grams(chunk["text"] + chunk["source"])  # 文件名也参与，等于给标题加了权重
    hit = len(q & c)
    return hit / len(q)

    '''return hit / base_n'''

def retrieve(query: str, top_k: int = 3):
    chunks = load_chunks()
    ranked = sorted(((score(query, c), c) for c in chunks), key=lambda x: x[0], reverse=True)
    return [(s, c) for s, c in ranked[:top_k]]


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "退款多久能到账"
    print(f"知识库共 {len(load_chunks())} 段\n")
    print(f"问题：{query}\n")
    print("=" * 60)
    for rank, (s, c) in enumerate(retrieve(query), 1):
        print(f"\n[第 {rank} 名] 分数 {s:.2f}  来源 {c['id']}")
        print(f"  {c['text'][:90]}...")
    print("\n" + "=" * 60)
    print("现在试试：")
    print("  1. 把问题换成 '你们发什么快递'，看第一名换成了谁")
    print("  2. 换成 '东西坏了怎么办'，看分数掉到多少（字面不重合，检索就瘸了）")
    print("  3. 换成 '今天天气怎么样'，看它硬塞给你什么（这就是答非所问的源头）")


if __name__ == "__main__":
    main()
