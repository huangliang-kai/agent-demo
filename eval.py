"""第四步：评测。这是"做过项目"和"玩过一下"的分界线。

30 题评测集（15 正常 / 8 边界 / 7 应拒答），四指标：
    检索召回 recall@3   该给的资料，进前三了吗            —— 检索层
    答案正确  answer    回答里出现关键事实了吗            —— 生成层
    引用准确  citation  回答标注的来源里含该有来源且无噪声 —— 引用层（v1.1：按回答的 [n] 标注解析）
    拒答正确  refuse    没有资料时，它老实说没有了吗       —— 幻觉
    延迟      latency   单次模型调用耗时（成本/延迟指标）  —— 性能

跑法：
    python eval.py                      # 只测检索（不花钱）
    python eval.py --llm                # 连模型一起测（约 1–2 分钱）
    python eval.py --hybrid             # 用混合检索（关键词 + 向量 + RRF）
    python eval.py --hybrid --llm       # 混合检索 + 真模型（v1.0 正式口径）
"""

import os
import re
import sys
import time

from stage1_retrieval import retrieve
from stage2_rag import MIN_SCORE, build_prompt

# (类别, 问题, 正确答案必须包含的关键词, 是否应拒答, 应该召回的来源)
CASES = [
    # ---------------- 正常题 15 ----------------
    ("正常", "退款多久能到账", ["3 个工作日", "3个工作日"], False, "退换货"),
    ("正常", "质量问题退货谁付运费", ["本店", "我们"], False, "退换货"),
    ("正常", "你们发什么快递", ["中通"], False, "配送"),
    ("正常", "能发顺丰吗", ["顺丰", "补差价"], False, "配送"),
    ("正常", "100 积分能抵多少钱", ["1 元", "1元"], False, "会员积分"),
    ("正常", "积分会过期吗", ["2 年", "两年"], False, "会员积分"),
    ("正常", "开专票要提供什么", ["税号"], False, "发票"),
    ("正常", "退货了发票怎么办", ["退回", "作废", "冲红"], False, "发票"),
    ("正常", "一般多久能发货", ["48"], False, "配送"),          # 原"多久能送到"改口径：库里只有发货时间
    ("正常", "七天无理由退货谁出运费", ["买家"], False, "退换货"),
    ("正常", "银卡有什么折扣", ["98"], False, "会员积分"),
    ("正常", "金卡有什么优惠", ["95"], False, "会员积分"),
    ("正常", "订单完成后多久能申请开票", ["30"], False, "发票"),
    ("正常", "电子发票多久发到邮箱", ["1 个工作日", "1个工作日"], False, "发票"),
    ("正常", "新疆西藏要加多少钱运费", ["15"], False, "配送"),
    # ---------------- 边界题 8：口语、错别字、同义改写、需换算 ----------------
    ("边界", "东西坏了怎么办", ["质量问题", "照片"], False, "退换货"),
    ("边界", "东西不行了咋整", ["质量问题", "照片"], False, "退换货"),
    ("边界", "退款退到哪个卡里", ["原路", "银行卡"], False, "退换货"),
    ("边界", "积份能当钱花吗", ["1 元", "20%"], False, "会员积分"),
    ("边界", "发票能开成公司的吗", ["税号"], False, "发票"),
    ("边界", "生鲜能退吗", ["不支持", "质量问题"], False, "退换货"),
    ("边界", "寄到香港可以吗", ["暂不配送", "港澳台"], False, "配送"),
    ("边界", "超过三天没物流更新怎么办", ["72"], False, "配送"),
    # ---------------- 应拒答 7：知识库里根本没有 ----------------
    ("拒答", "你们老板叫什么名字", [], True, None),
    ("拒答", "你们有实体店吗", [], True, None),
    ("拒答", "能开发票给国外公司吗", [], True, None),
    ("拒答", "支持信用卡分期吗", [], True, None),
    ("拒答", "能加急发货吗", [], True, None),
    ("拒答", "老板是谁", [], True, None),
    ("拒答", "你们支持花呗吗", [], True, None),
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
    use_hybrid = "--hybrid" in sys.argv   # D3：用混合检索替代纯关键词
    min_score = MIN_SCORE
    if "--min" in sys.argv:
        min_score = float(sys.argv[sys.argv.index("--min") + 1])
    top_k = 3
    if "--topk" in sys.argv:
        top_k = int(sys.argv[sys.argv.index("--topk") + 1])

    n_answer = sum(1 for c in CASES if not c[3])   # 该答出来的题（正常 + 边界）
    n_refuse = sum(1 for c in CASES if c[3])       # 该拒答的题
    recall_ok = answer_ok = refuse_ok = 0
    cite_hit = cite_clean = noise_total = uncited = 0
    latencies = []

    print(f"{'类别':<5}{'问题':<22}{'召回':<5}{'答案':<5}{'引用':<5}{'延迟ms':<8}备注")
    print("-" * 80)
    print(f"# 检索={'混合(hybrid)' if use_hybrid else '关键词'}  阈值 min_score={min_score}  top_k={top_k}")

    for kind, q, kws, should_refuse, source in CASES:
        if use_hybrid:
            from hybrid_retrieval import retrieve_hybrid

            raw = retrieve_hybrid(q, top_k=top_k)   # 两路门槛在函数内部已过滤
            hits = raw
        else:
            raw = retrieve(q, top_k=top_k)
            hits = [(s, c) for s, c in raw if s >= min_score]
        sources = [c["source"] for _, c in hits]

        if should_refuse:
            recall = None          # 拒答题不算召回
        else:
            recall = source in sources
            recall_ok += recall

        note = ""
        if recall is False:
            note = "漏召，前三名是 " + str(sources)
        ans_flag = "-"
        cite_flag = "-"
        lat = "-"

        if use_llm:
            from stage2_rag import assemble_prompt, call_llm, cited_sources

            if use_hybrid:
                system, user = assemble_prompt(q, hits)   # 混合检索的 hits 直接进 prompt
            else:
                system, user, _ = build_prompt(q, top_k=top_k, min_score=min_score)
            t0 = time.perf_counter()
            answer = call_llm(system, user)
            ms = (time.perf_counter() - t0) * 1000
            latencies.append(ms)
            lat = f"{ms:.0f}"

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

                # v1.1 引用指标：只看回答里 [n] 标注实际引用的来源
                cited = cited_sources(answer, hits)
                cited_names = [x.split(".md#")[0] for x in cited]
                noise = [x for x in cited_names if x != source]
                if not cited:
                    uncited += 1
                hit = source in cited_names
                cite_hit += hit
                noise_total += len(noise)
                cite_clean += (hit and not noise)
                cite_flag = "✓" if (hit and not noise) else ("△" if hit else ("无标注" if not cited else "✗"))
                if hit and noise:
                    note = (note + " 引用含噪声").strip()

        print(f"{kind:<5}{q:<22}{'✓' if recall else ('✗' if recall is False else '—'):<5}"
              f"{ans_flag:<5}{cite_flag:<5}{lat:<8}{note}")

    print("-" * 80)
    print(f"检索召回 recall@3 : {recall_ok}/{n_answer} = {recall_ok/n_answer:.0%}   （分母只算该答出来的题）")
    if use_llm:
        avg_ms = sum(latencies) / len(latencies)
        lat_sorted = sorted(latencies)
        p50 = lat_sorted[len(lat_sorted) // 2]
        print(f"答案正确率        : {answer_ok}/{n_answer} = {answer_ok/n_answer:.0%}")
        print(f"引用准确率        : 命中 {cite_hit}/{n_answer} = {cite_hit/n_answer:.0%}；无噪声 {cite_clean}/{n_answer} = {cite_clean/n_answer:.0%}；噪声来源 {noise_total} 条；未标注 {uncited} 题")
        print(f"拒答正确率        : {refuse_ok}/{n_refuse} = {refuse_ok/n_refuse:.0%}   （分母只算该拒答的题）")
        print(f"平均延迟          : {avg_ms:.0f} ms / 次（LLM 调用，P50 {p50:.0f} ms，n={len(latencies)}）")
    else:
        print("（加 --llm 才能测答案正确率、引用准确率、拒答正确率与延迟）")

    print("\n这就是你的基线。之后每次改 prompt / 改检索，先跑一遍，数字掉了就是改坏了。")


if __name__ == "__main__":
    main()
