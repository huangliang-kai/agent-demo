"""D2：引用来源核对（10 题）。

对每道题跑一遍真实链路（检索 -> prompt -> 模型回答），把三样东西并排记下来：
    1. 程序给出的系统级来源（hits 里 >= MIN_SCORE 的 chunk，不依赖模型）
    2. 模型在回答末尾自己写的括号标注
    3. 这题该引用的来源（人工标注的 gold）

核对两件事：
    关键来源有没有出现在系统来源里（没出现 = 引用缺失）
    系统来源里有没有和问题无关的 chunk（多余 = 噪声引用，会拉低引用准确率）

跑法：
    python check_citations.py                 # 打印 markdown 表
    python check_citations.py > out.md        # 重定向到文件
"""

import os
import re
import sys

from stage1_retrieval import retrieve
from stage2_rag import MIN_SCORE, build_prompt, call_llm

# (问题, 该引用的来源, 是否应拒答)
CASES = [
    ("退款多久能到账", "退换货", False),
    ("质量问题退货谁付运费", "退换货", False),
    ("你们发什么快递", "配送", False),
    ("100 积分能抵多少钱", "会员积分", False),
    ("开专票要提供什么", "发票", False),
    ("退货了发票怎么办", "发票", False),
    ("能发顺丰吗", "配送", False),
    ("东西不行了咋整", "退换货", False),      # 边界：口语，基线漏召
    ("你们老板叫什么名字", None, True),        # 应拒答
    ("支持信用卡分期吗", None, True),          # 应拒答
]


def main():
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("没有 DEEPSEEK_API_KEY，无法核对模型标注。", file=sys.stderr)
        sys.exit(1)

    top_k = 3
    rows = []
    sys_hit = sys_miss = sys_noise = refuse_ok = 0

    for q, gold, should_refuse in CASES:
        system, user, hits = build_prompt(q, top_k=top_k, min_score=MIN_SCORE)
        answer = call_llm(system, user).strip().replace("\n", " ")

        # 系统级来源：与 stage2_rag.main 里的拼法保持一致
        sources = []
        for _, c in hits:
            item = f"{c['source']}.md#{c['id'].split('#')[-1]}"
            if item not in sources:
                sources.append(item)
        src_names = [c["source"] for _, c in hits]
        model_tag = re.findall(r"[（(]([^（）()]+)[）)]\s*$", answer)

        if should_refuse:
            refused = ("没有" in answer) or ("人工" in answer)
            refuse_ok += refused
            verdict = "拒答正确" if refused else "该拒答却答了"
            sys_state = "—"
        else:
            hit = gold in src_names
            sys_hit += hit
            sys_miss += (not hit)
            noise = [s for s in src_names if s != gold]
            sys_noise += len(noise)
            verdict = "关键来源命中" if hit else "关键来源缺失"
            if hit and noise:
                verdict += f"；含 {len(noise)} 条噪声来源"
            sys_state = "✓" if hit else "✗"

        rows.append((q, sys_state, "、".join(sources) or "无", "、".join(model_tag) or "无", verdict, answer[:46]))

    print("| # | 问题 | 关键来源在系统来源中 | 系统来源（程序生成） | 模型自标 | 核对结论 | 回答摘要 |")
    print("|---|---|---|---|---|---|---|")
    for i, r in enumerate(rows, 1):
        print(f"| {i} | {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")
    print()
    n = len(CASES)
    n_answer = sum(1 for c in CASES if not c[2])
    n_refuse = n - n_answer
    print(f"- 关键来源命中：{sys_hit}/{n_answer}；缺失 {sys_miss} 题")
    print(f"- 噪声来源：{sys_noise} 条（命中题的系统来源里，除 gold 外的来源条数）")
    print(f"- 应拒答题：{n_refuse} 题，模型拒答 {refuse_ok}/{n_refuse}")


if __name__ == "__main__":
    main()
