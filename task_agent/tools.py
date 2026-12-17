"""工具层：模型不能执行代码，它只会"申请"。真正干活的是这三个函敱。"""

import json
import re

from stage1_retrieval import retrieve
from stage2_rag import MIN_SCORE

ORDERS = {
    "A1001": {"order_id": "A1001", "status": "已签收", "amount": 299.0, "paid_at": "2026-12-02", "freight": 0},
    "A1002": {"order_id": "A1002", "status": "运输中", "amount": 89.0, "paid_at": "2026-12-09", "freight": 0},
}


def search_kb(query: str) -> str:
    hits = [(s, c) for s, c in retrieve(query) if s >= MIN_SCORE]
    if not hits:
        return "没有找到相关资料"
    # 返回 3 段不是 2 段：问"运费谁出"时，无理由和质量问题恰好是两段，
    # 只给 2 段就会把其中一个挤掉，模型只能答一半。
    return "\n".join(f"[{c['source']}] {c['text']}" for _, c in hits[:3])


def get_order(order_id: str) -> str:
    o = ORDERS.get(order_id.strip().upper())
    return json.dumps(o, ensure_ascii=False) if o else f"订单 {order_id} 不存在"


def calc(expr: str) -> str:
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expr):
        return "表达式非法：只支持数字和 + - * / ( )"
    try:
        return str(eval(expr, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"计算出错：{e}"


TOOLS = {
    "search_kb": search_kb,
    "get_order": get_order,
    "calc": calc,
}

TOOL_DOC = """
- search_kb(query)：在店铺知识库（退换货、配送、会员积分、发票）里检索。query 用短关键词，别写整句。
- get_order(order_id)：按订单号查状态、金额、付款日期。订单号形如 A1001。
- calc(expr)：算数，只支持数字和 + - * / ( )。
"""

ERROR_MARKS = ("不存在", "非法", "出错", "未知工具")


def is_error(text: str) -> bool:
    return any(m in text for m in ERROR_MARKS)
