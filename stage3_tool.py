"""
第三步：工具调用（function calling）到底是什么。

一句话：模型不能执行代码，它只会"申请"——给我个函数名和参数，你去跑，跑完把结果塞回来。
所谓 Agent，就是这个"申请-执行-回填"的循环转几圈。

跑法：
    python stage3_tool.py --mock     # 离线，用假模型演示循环，不花钱
    python stage3_tool.py            # 真模型，需要 DEEPSEEK_API_KEY

官方文档（对着看工具 schema 长什么样）：
    OpenAI  https://developers.openai.com/api/docs/guides/function-calling
    Claude  https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview
"""

import json
import os
import sys

# ---------------------------------------------------------------- 假数据
ORDERS = {
    "A1001": {"order_id": "A1001", "status": "已签收", "amount": 299.0, "paid_at": "2026-12-02"},
    "A1002": {"order_id": "A1002", "status": "运输中", "amount": 89.0, "paid_at": "2026-12-09"},
}

# ---------------------------------------------------------------- 工具定义
# 注意 description 不是写给人看的，是写给模型看的。
# 模型只会根据 description 判断"该不该调我""参数填什么"。
# 写得含糊 -> 模型调错 -> 这就是最典型的"工具调用错误"故障。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "根据订单号查询订单的状态、金额和付款日期。订单号形如 A1001。",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "订单号，例如 A1001"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_refund_ticket",
            "description": "为用户创建一张退款工单。只有在用户明确要求退款、且已经确认过订单信息后才调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号"},
                    "reason": {"type": "string", "description": "退款原因，用一句话描述"},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
]


def execute_tool(name: str, args: dict) -> str:
    """真正干活的还是你的普通函数。模型只是决定"调哪个、传什么"。"""
    if name == "get_order":
        order = ORDERS.get(args.get("order_id", ""))
        return json.dumps(order, ensure_ascii=False) if order else "订单不存在"
    if name == "create_refund_ticket":
        return f"工单已创建：订单 {args.get('order_id')}，原因「{args.get('reason')}」，预计 1 个工作日内处理"
    return f"未知工具：{name}"


# ---------------------------------------------------------------- 假模型（离线演示用）
def mock_llm(messages):
    """模拟模型的两次反应：先要数据，再给答案。用来展示循环结构，不代表真实模型行为。"""
    has_tool_result = any(m["role"] == "tool" for m in messages)
    if not has_tool_result:
        return {
            "content": None,
            "tool_calls": [
                {"id": "call_1", "name": "get_order", "args": {"order_id": "A1001"}}
            ],
        }
    return {
        "content": "订单 A1001 已签收，金额 299 元，12 月 2 日付款。签收在 7 天内，支持无理由退货（退换货）。",
        "tool_calls": [],
    }


# ---------------------------------------------------------------- 真模型
def real_llm(messages):
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    resp = client.chat.completions.create(
        model="deepseek-flash", messages=messages, tools=TOOLS, temperature=0
    )
    msg = resp.choices[0].message
    calls = []
    for tc in msg.tool_calls or []:
        calls.append({"id": tc.id, "name": tc.function.name, "args": json.loads(tc.function.arguments)})
    return {"content": msg.content, "tool_calls": calls, "_raw": msg}


def main():
    question = "帮我查下 A1001 这单，我想退掉"
    use_mock = "--mock" in sys.argv or "DEEPSEEK_API_KEY" not in os.environ
    llm = mock_llm if use_mock else real_llm

    print(f"模式：{'mock（假模型，演示循环）' if use_mock else 'real（真模型）'}")
    print(f"用户：{question}\n" + "=" * 60)

    messages = [
        {"role": "system", "content": "你是售后助手，查订单必须调工具，不要凭空猜订单信息。"},
        {"role": "user", "content": question},
    ]

    for turn in range(1, 6):  # 最多 5 圈，防止模型无限调工具（这叫"循环上限"，生产必须写）
        print(f"\n--- 第 {turn} 圈：模型 ---")
        out = llm(messages)
        print("content :", out["content"])
        print("tool_calls:", json.dumps(out["tool_calls"], ensure_ascii=False))

        if not out["tool_calls"]:
            print("\n" + "=" * 60 + "\n最终回答：" + (out["content"] or ""))
            return

        # 把模型的"申请"记进对话，然后替它执行
        if "_raw" in out:
            messages.append(out["_raw"])
        else:
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)},
                        }
                        for c in out["tool_calls"]
                    ],
                }
            )

        for c in out["tool_calls"]:
            print(f"\n--- 你的代码在干活：调 {c['name']}({c['args']}) ---")
            result = execute_tool(c["name"], c["args"])
            print("返回给模型：", result)
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})

    print("\n达到 5 圈上限，强制停止。这本身就是 Agent 常见故障之一。")


if __name__ == "__main__":
    main()
