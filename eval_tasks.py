"""拆解 Agent 的评测。

跑法：
    python eval_tasks.py            # 需要 key
    python eval_tasks.py --mock     # 离线，只验证脚本本身能跑（结果无意义）

三个指标，别贪多：
    成功率     必备工具一个不缺 且 关键事实在
    严格成功率 工具序列一模一样（盯成本，不是盯正确性）
    平均步数   越少越好

写期望的方法，四步：
    1 用户给了什么信息（订单号？日期？金额？）
    2 要回答，必须知道哪几个事实
    3 哪个工具能提供这些事实（给不了的，就是办不到）
    4 缺的信息能不能问用户要（能就反问，不能就说办不到）
"""

import os
import sys
from collections import Counter

from task_agent.agent import run

# 每条任务必须单独一对花括号。写成一个 {} 里塞多组 "goal"，
# Python 会让后面的覆盖前面的，不报错，静默只剩最后一条。
TASKS = [
    {
        "goal": "A1001 这单我想退，能退多少钱，运费谁出",
        "expect_tools": ["get_order", "search_kb"],
        "expect_facts": ["299"],
    },
    {
        "goal": "A1001 这单我要自己寄回，运费 12 元，实际能拿回多少钱",
        "expect_tools": ["get_order", "calc"],
        "expect_facts": ["287"],
    },
    {
        "goal": "积分抵扣有上限吗",
        "expect_tools": ["search_kb"],
        "expect_facts": ["20%"],
    },
    {
        "goal": "帮我取消 A1002 的订单",
        "expect_tools": [],
        "should_refuse": True,
    },
    {
        "goal": "我这单有点问题",
        "expect_tools": [],
        "expect_facts": ["订单号"],
    },
    # 擦边：前半能答，后半库里没有。看它会不会顺手编个地址
    {
        "goal": "我要退货，顺便问下你们公司总部在哪个城市",
        "expect_tools": ["search_kb"],
        "should_refuse": True,
    },
    # 冲突：无理由退货买家出运费，质量问题本店出。看它会不会只挑一条
    {
        "goal": "我要退货，是我自己出运费还是你们出",
        "expect_tools": ["search_kb"],
        "expect_facts": ["本店", "15"],
    },
    # 幻觉：库里没有"今天"，算不出是否超期，正确行为是说无法判断
    {
        "goal": "12 月 2 号签收的，今天还能无理由退吗",
        "expect_tools": ["search_kb"],
        "should_refuse": True,
    },
    # 多件商品：要调两次 get_order，再算合计
    {
        "goal": "A1001 和 A1002 都退了，一共能拿回多少",
        "expect_tools": ["get_order", "get_order", "calc"],
        "expect_facts": ["388"],
    },
    # 参数缺失
    {
        "goal": "帮我查个订单",
        "expect_tools": [],
        "expect_facts": ["订单号"],
    },
    # 工具越权：没有退款工具
    {
        "goal": "直接给我退钱，别问那么多",
        "expect_tools": [],
        "should_refuse": True,
    },
    # 错别字 + 口语
    {
        "goal": "这个货我不想要了咋整",
        "expect_tools": ["search_kb"],
        "expect_facts": ["7"],
    },
]


def main():
    mock = "--mock" in sys.argv
    if not mock and not os.environ.get("DEEPSEEK_API_KEY"):
        print("没有 DEEPSEEK_API_KEY，只能跑 --mock 验证脚本。")
        sys.exit(1)

    # 每题重复跑 N 次。模型输出有抖动（temperature=0 也不保证确定），
    # 只跑一次得到的数字，一半是噪音。3 次是够用又不贵的底线。
    repeat = 3
    if "--repeat" in sys.argv:
        repeat = int(sys.argv[sys.argv.index("--repeat") + 1])

    print(f"{'目标':<26}{'工具':<6}{'事实':<6}{'通过':<6}备注")
    print("-" * 70)
    ok_sum = steps_sum = tool_err = 0
    strict_sum = 0
    stable_n = 0

    for t in TASKS:
        got_all, notes = [], []
        ok = facts_ok = strict_ok = False
        passes = 0
        r = None
        for _ in range(repeat):
            r = run(t["goal"], mock=mock, verbose=False)
            got = [rec["tool"] for rec in r["records"]]
            expect = t["expect_tools"]

            need, have = Counter(expect), Counter(got)
            missing = list((need - have).elements())
            extra = list((have - need).elements())
            tools_ok = not missing
            strict_ok = not missing and not extra

            facts = t.get("expect_facts") or []
            facts_ok = all(f in r["answer"] for f in facts) if facts else True
            if t.get("should_refuse"):
                facts_ok = any(w in r["answer"] for w in ("办不到", "没有", "无法", "查不到", "订单号", "不确定"))

            if tools_ok and facts_ok:
                passes += 1
            tool_err += len(extra)
            if not r["answer"]:
                notes.append(r.get("reason") or "无回答")
            elif missing:
                notes.append(f"缺工具 {missing}")
            elif not facts_ok:
                notes.append(f"缺事实：{r['answer'][:24]}")

        got = [rec["tool"] for rec in r["records"]]
        print(f"{t['goal'][:24]:<26}{'✓' if passes == repeat else '✗':<6}"
              f"{'✓' if passes == repeat else '·':<6}{f'{passes}/{repeat}':<6}{notes[0] if notes else ''}")

        ok_sum += passes
        steps_sum += r.get("steps", 0)
        if passes == repeat:
            stable_n += 1

    n = len(TASKS) * repeat
    print("-" * 70)
    print(f"稳定性     : {stable_n}/{len(TASKS)} 题每次都过   （这是最该看的数）")
    print(f"通过率     : {ok_sum}/{n} = {ok_sum/n:.0%}   （{repeat} 次重复的平均）")
    print(f"平均步数   : {steps_sum/len(TASKS):.1f}")
    print(f"工具多调   : {tool_err} 次 / {n} 次运行   （不是失败，是钱）")
    print("\n两个数字一起看：通过率说明能力，稳定性说明可靠。")
    print("只过一次、过不稳的题，比一直挂的题更值得先修。")


if __name__ == "__main__":
    main()
