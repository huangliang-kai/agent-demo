"""命令行入口。

    python run_task.py --mock                    离线看拆解和执行流程，不花钱
    python run_task.py "A1001 这单我想退，能退多少"    真模型

看什么：
  1. 计划那 3 行——它对目标的理解对不对
  2. 第 1 步故意写错订单号，然后被修好——这是"失败恢复"
  3. 最后那句回答，有没有编造执行结果里没有的东西
"""

import sys

from task_agent.agent import run

DEFAULT_GOAL = "A1001 这单我想退，能退多少钱，运费谁出"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    goal = args[0] if args else DEFAULT_GOAL
    mock = "--mock" in sys.argv

    print(f"目标：{goal}")
    print(f"模式：{'mock（假模型）' if mock else '真模型'}")
    print("=" * 62)

    r = run(goal, mock=mock)

    print("\n" + "=" * 62)
    print(f"成功：{r['ok']}   步数：{r.get('steps')}   修复次数：{r.get('repairs', 0)}")
    if r.get("reason"):
        print(f"失败原因：{r['reason']}")
    print(f"回答：{r['answer']}")

    print("\n--- 你要自己判断的三件事 ---")
    print("1. 计划里有没有多余的步骤？少一步还能成吗？")
    print("2. 失败的那步，是工具写错还是模型拆错？这两者修法不一样。")
    print("3. 回答里的每个数字，在执行结果里都能找到出处吗？")


if __name__ == "__main__":
    main()
