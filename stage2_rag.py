"""
第二步：把检索结果拼成 prompt，发给模型。

这一版是"RAG"的全部真相，就三步：
    检索 -> 塞进 prompt -> 让模型只依据资料回答

跑法：
    python stage2_rag.py --no-llm "退款多久能到账"      # 只看 prompt，不花钱
    set DEEPSEEK_API_KEY=sk-xxx 然后 python stage2_rag.py "退款多久能到账"

KEY 去哪拿：https://platform.deepseek.com  充值 10 块能跑一个月
模型名用 deepseek-flash，官方价格页：https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
"""

import os
import sys

from stage1_retrieval import retrieve

# ---------------------------------------------------------------- prompt 设计
# 整个 system prompt 就四句话，每句都在解决一个具体问题，不是凑字数：
#   1 角色   -> 限定它别说自己是 AI、别聊闲天
#   2 唯一依据 -> 这是防幻觉的核心，删掉这句幻觉立刻变多（第 1 周 D6 你会亲手验证）
#   3 兜底话术 -> 明确给出"没有就说没有"的句子，不然模型倾向硬编一个
#   4 格式   -> 限定长度 + 强制标注来源，这两条让评测能自动判分
SYSTEM_PROMPT = """你是「小满便利店」的售后客服助手。
只能依据【资料】里的内容回答，资料里没有的，直接回答"资料里没有这条，建议联系人工客服"。
回答不超过 80 字，不要寒暄，不要重复问题。
在回答末尾用括号标注依据的资料名，例如：（退换货）。"""

USER_TEMPLATE = """【资料】
{context}

【问题】
{question}"""


MIN_SCORE = 0.10  # 全局唯一的阈值开关。改这里，或者命令行 --min 0.15


def assemble_prompt(question: str, hits):
    """把已经检索好的 hits 拼成 (system, user)。检索来源可换（关键词 / 混合），拼 prompt 不变。"""
    if not hits:
        return SYSTEM_PROMPT, "【资料】\n（无相关资料）\n\n【问题】\n" + question
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for _, c in hits)
    return SYSTEM_PROMPT, USER_TEMPLATE.format(context=context, question=question)


def build_prompt(question: str, top_k: int = 3, min_score: float = None):
    if min_score is None:
        min_score = MIN_SCORE
    hits = [(s, c) for s, c in retrieve(question, top_k=top_k) if s >= min_score]
    system, user = assemble_prompt(question, hits)
    return system, user, hits



def call_llm(system: str, user: str) -> str:
    from openai import OpenAI  # 懒加载：没装包也能先看 prompt

    client = OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",  # DeepSeek 兼容 OpenAI 格式，只换 base_url
    )
    resp = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ], 
        temperature=0,  # 客服场景不要随机性，要可复现，评测才有意义
    )
    return resp.choices[0].message.content


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    no_llm = "--no-llm" in sys.argv
    question = args[0] if args else "退款多久能到账"

    system, user, hits = build_prompt(question)

    print("=" * 60)
    print("【这次真正发给模型的东西，一字不差】\n")
    print("--- system ---")
    print(system)
    print("\n--- user ---")
    print(user)
    print("=" * 60)

    if no_llm or "DEEPSEEK_API_KEY" not in os.environ:
        print("\n（没检测到 API key 或加了 --no-llm，到此为止）")
        print("看完这段你应该明白：模型能看到的信息，只有上面这些。")
        print("它答错了，先问自己：该给的资料我给到了吗？")
        return

    print("\n【模型回答】\n")
    answer = call_llm(system, user)
    print(answer)

    # 系统级引用：来源由程序从 hits 直接生成，不依赖模型自觉标注
    sources = []
    for _, c in hits:
        item = f"{c['source']}.md#{c['id'].split('#')[-1]}"
        if item not in sources:
            sources.append(item)
    print("\n[来源：" + "、".join(sources) + "]" if sources else "\n[来源：无]")

if __name__ == "__main__":
    main()
