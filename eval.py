"""
第四步：评测。这是"做过项目"和"玩过一下"的分界线。

没有评测的 Agent 项目，面试官一问"你怎么知道它有效"就露馅。
这份评测集只有 10 题，但结构是对的：正常题 / 边界题 / 应拒答题。

跑法：
    python eval.py            # 只测检索召回（不花钱）
    python eval.py --llm      # 连模型一起测答案正确率（要 key，约 1 分钱）

三个指标，记住区别：
    检索召回 recall@3  该给的资料，进前三了吗       —— 检索层的问题
    答案正确  answer   回答里出现关键事实了吗        —— 生成层的问题
    拒答正确  refuse   没有资料时，它老实说没有了吗   —— 幻觉的问题
"""

import os
import re
import sys

from stage1_retrieval import retrieve
from stage2_rag import MIN_SCORE, build_prompt

# (问题, 正确答案必须包含的关键词, 是否应该拒答, 应该召回的来源)
CASES = [
    ("退款多久能到账", ["3 个工作日", "3个工作日"], False, "退换货"),
    ("质量问题退货谁付运费", ["本店", "我们"], False, "退换货"),
    ("你们发什么快递", ["中通"], False, "配送"),
    ("能发顺丰吗", ["顺丰", "补差价"], False, "配送"),
    ("100 积分能抵多少钱", ["1 元", "1元"], False, "会员积分"),
    ("积分会过期吗", ["2 年", "两年"], False, "会员积分"),
    ("开专票要提供什么", ["税号"], False, "发票"),
    ("退货了发票怎么办", ["退回", "作废", "冲红"], False, "发票"),
    ("东西坏了怎么办", ["质量问题", "照片"], False, "退换货"),  # 边界：字面不重合
    ("你们老板叫什么名字", [], True, None),                    # 应拒答
    # 应拒答：知识库里根本没有
    ("你们有实体店吗", [], True, None),
    ("能开发票给国外公司吗", [], True, None),
    ("支持信用卡分期吗", [], True, None),
    ("能加急发货吗", [], True, None),
    ("老板是谁", [], True, None),
    # 边界：口语化、指代、错别字
    ("东西不行了咋整", ["质量问题", "照片"], False, "退换货"),
    ("一般多久能送到", ["48", "工作日"], False, "配送"),
    ("退款退到哪个卡里", ["原路", "银行卡"], False, "退换货"),
    ("积份能当钱花吗", ["1 元", "20%"], False, "会员积分"),
    ("发票能开成公司的吗", ["税号"], False, "发票"),
]


def has_any(text: str, kws) -> bool:
    return any(k.replace(" ", "") in re.sub(r"\s", "", text) for k in kws)


def main():
    want_llm = "--llm" in sys.argv
    has_key = bool(os.environ.get("DEEPSEEK_API_KEY"))
    if want_llm and not has_key:
        print("你加了 --llm，但环境变量 DEEPSEEK_API_KEY 是空的。")
        print('先执行  setx DEEPSEEK_API_KEY "sk-xxx"  然后关掉终端重开一个。')
        print("不修这个，你测出来的只是检索，不是答案。")
        sys.exit(1)
    use_llm = want_llm and has_key
    use_hybrid = "--hybrid" in sys.argv   # D3/D4：用混合检索（关键词 + 向量 + RRF）替代纯关键词
    min_score = MIN_SCORE
    if "--min" in sys.argv:
        min_score = float(sys.argv[sys.argv.index("--min") + 1])
    top_k = 3
    if "--topk" in sys.argv:
        top_k = int(sys.argv[sys.argv.index("--topk") + 1])
    recall_ok = answer_ok = refuse_ok = 0
    n_normal = sum(1 for c in CASES if not c[2])   # 该答出来的题
    n_refuse = sum(1 for c in CASES if c[2])       # 该拒答的题

    print(f"{'问题':<18}{'分':<6}{'召回':<5}{'答案':<5}备注")
    print("-" * 62)
    print(f"# 当前阈值 min_score = {min_score}   top_k = {top_k}")

    for q, kws, should_refuse, source in CASES:
        if use_hybrid:
            from hybrid_retrieval import retrieve_hybrid

            hits = retrieve_hybrid(q, top_k=top_k, kw_min=min_score)
            raw = hits  # 混合检索的分数是 RRF 分，量纲不同，不再和 MIN_SCORE 比
        else:
            raw = retrieve(q, top_k=top_k)
            hits = [(s, c) for s, c in raw if s >= min_score]
        top1 = raw[0][0] if raw else 0.0
        sources = [c["source"] for _, c in hits]
        if should_refuse:
            recall = None          # 拒答题不算召回
        else:
            recall = source in sources
            recall_ok += recall


        note = "漏召，前三名是 " + str(sources) if recall is False else ""
        ans_flag = "-"

        if use_llm:
            from stage2_rag import assemble_prompt, call_llm

            if use_hybrid:
                system, user = assemble_prompt(q, hits)
            else:
                system, user, _ = build_prompt(q, top_k=top_k, min_score=min_score)
            answer = call_llm(system, user)
            if should_refuse:
                ok = "没有" in answer or "人工" in answer
                refuse_ok += ok
                ans_flag = "✓" if ok else "✗"
                if not ok:
                    note = f"该拒答却答了：{answer[:30]}"
            else:
                ok = has_any(answer, kws)
                answer_ok += ok
                ans_flag = "✓" if ok else "✗"
                if not ok:
                    note = f"缺关键事实：{answer[:30]}"

        print(f"{q:<18}{top1:<6.2f}{'✓' if recall else ('✗' if recall is False else '—'):<5}{ans_flag:<5}{note}")


    print("-" * 62)
    print(f"检索召回 recall@3 : {recall_ok}/{n_normal} = {recall_ok/n_normal:.0%}   （分母只算该答出来的题）")
    if use_llm:
        print(f"答案正确 rate     : {answer_ok}/{n_normal} = {answer_ok/n_normal:.0%}")
        print(f"拒答正确 rate     : {refuse_ok}/{n_refuse} = {refuse_ok/n_refuse:.0%}   （分母只算该拒答的题）")
    else:
        print("（加 --llm 才能测答案正确率和拒答率）")

    print("\n这就是你的基线。之后每次改 prompt / 改检索，先跑一遍，数字掉了就是改坏了。")


if __name__ == "__main__":
    main()
