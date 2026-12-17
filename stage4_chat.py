"""
第四步：记忆。

结论先给你：所谓"短期记忆"，就是一个 list。你把历史消息一直带在 messages 里，
模型就"记得"。你不带，它就"失忆"。没有任何隐藏机制。

真正难的不是记住，是**记住多少**——上下文会一直涨，涨到你付不起、也塞不下。

跑法：
    python stage4_chat.py                 # 有记忆
    python stage4_chat.py --no-memory     # 无记忆，对比看它怎么断片
    python stage4_chat.py --interactive   # 自己随便聊（要 key）
"""

import os
import sys

from stage2_rag import SYSTEM_PROMPT, USER_TEMPLATE, build_prompt, call_llm, retrieve
from stage1_retrieval import retrieve as _r

MAX_TURNS = 6  # 只保留最近 6 轮，超了就丢最早的。这就是最粗暴的"上下文裁剪"

# 四个问题，后两个故意带指代，考记忆
SCRIPT = [
    "质量问题退货，运费谁出",
    "那退款多久能到账",
    "那能退到微信吗",
    "那超过 15 天呢",
]


def turn_messages(history, question, use_memory=True, max_turns=MAX_TURNS):
    """拼出这一轮要发给模型的完整 messages。记忆的全部秘密就在这 4 行。"""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if use_memory:
        msgs += history[-max_turns * 2 :]  # 负索引切片 = 只留最近 N 轮
    # 检索永远只看"当前这一句"，不看历史。这是个坑，第 2 周你会来修
    system, user, hits = build_prompt(question)
    msgs.append({"role": "user", "content": user})
    return msgs, hits


def run(use_memory=True, interactive=False):
    has_key = "DEEPSEEK_API_KEY" in os.environ
    history = []
    print(f"模式：{'有记忆' if use_memory else '无记忆'} / "
          f"{'真模型' if has_key else '离线（只打印 messages）'}\n" + "=" * 60)

    questions = SCRIPT
    i = 0
    while True:
        if interactive:
            try:
                q = input("\n你：").strip()
            except EOFError:
                break
            if not q:
                break
        else:
            if i >= len(questions):
                break
            q = questions[i]
            i += 1
            print(f"\n用户：{q}")

        msgs, hits = turn_messages(history, q, use_memory)
        print(f"  ├ 检索命中 {len(hits)} 段：" + ("、".join(c["source"] for _, c in hits) or "无"))
        print(f"  └ 本次发给模型 {len(msgs)} 条消息（其中历史 {max(0, len(msgs) - 2)} 条）")

        if has_key:
            answer = call_llm_multi(msgs)
            print(f"  助手：{answer}")
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
        else:
            for m in msgs[1:-1]:
                print(f"     [{m['role']}] {m['content'][:60]}")
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": "（离线占位）"}]


def call_llm_multi(msgs):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    r = client.chat.completions.create(model="deepseek-flash", messages=msgs, temperature=0)
    return r.choices[0].message.content


if __name__ == "__main__":
    run(use_memory="--no-memory" not in sys.argv, interactive="--interactive" in sys.argv)
