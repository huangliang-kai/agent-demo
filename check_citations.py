"""D2：10 题引用核对。"""
import re
from stage2_rag import build_prompt, call_llm

# (问题, 应有来源, 是否应拒答)
CASES = [
    ("退款多久能到账", "退换货", False),
    ("质量问题退货谁付运费", "退换货", False),
    ("你们发什么快递", "配送", False),
    ("100 积分能抵多少钱", "会员积分", False),
    ("开专票要提供什么", "发票", False),
    ("退货了发票怎么办", "发票", False),
    ("能发顺丰吗", "配送", False),
    ("东西不行了咋整", "退换货", False),   # 边界：口语，基线会漏召
    ("你们老板叫什么名字", None, True),     # 应拒答
    ("支持信用卡分期吗", None, True),       # 应拒答
]

def system_sources(hits):
    """把 hits 拼成 ['退换货.md#6', ...]，和 stage2_rag.py 里的写法一致。"""
    sources = []
    for _, c in hits:
        item = f"{c['source']}.md#{c['id'].split('#')[-1]}"
        if item not in sources:
            sources.append(item)
    return sources


def main():
    for q, gold, should_refuse in CASES:
        system, user, hits = build_prompt(q)
        answer = call_llm(system, user).strip().replace("\n", " ")
        sources = system_sources(hits)
        # 取回答末尾括号里的标注，如 "...（退换货）" -> ["退换货"]
        tag = re.findall(r"[（(]([^（）()]+)[）)]\s*$", answer)

        print(f"问题：{q}")
        print(f"  系统来源：{'、'.join(sources) or '无'}")
        print(f"  模型自标：{'、'.join(tag) or '无'}")
        print(f"  应有来源：{gold or '应拒答'}")
        print(f"  回答：{answer[:70]}")
        print("-" * 50)


if __name__ == "__main__":
    main()
