"""Plan-and-Execute 小 Agent。

为什么不直接用 ReAct：这个任务（查订单 + 查政策 + 算钱）步骤是确定的，
一次性出计划更便宜（1 次调用）、更可审计（你能看到它打算干什么）、更好调试（错在哪步一目了然）。
ReAct 适合步骤不确定、需要边做边看的情况。

失败处理：某一步工具报错，只重规划那一步，不整体重来。重规划两次还不行就中止，
但把已经拿到的结果交出去——半成品比没有强，这也是生产系统该有的行为。
"""

import json
import os
import re

from task_agent.tools import TOOL_DOC, TOOLS, is_error

PLAN_SYSTEM = """你把用户目标拆成若干步骤，每步调用一个工具。

只输出 JSON，不要解释，不要 markdown 代码块。两种形态：
1) 能办：{"steps":[{"tool":"工具名","args":{"参数":"值"},"why":"一句话理由"}]}
2) 办不到或缺信息：{"steps":[],"ask":"一句话告诉用户缺什么，或者为什么办不到"}

可用工具：
""" + TOOL_DOC + """
规则：
1. 最多 4 步，能 2 步解决就别写 3 步。
2. 只要最终答案涉及数字运算（打折、减免、合计、差额），必须用 calc，
   且 calc 的 expr 里只能放数字和 + - * / ( )，不要放变量名或中文。
3. 需要订单号就用 get_order；需要政策就用 search_kb。
4. 目标里没有订单号、又明显在问某笔订单时，不要猜订单号，
   返回 {"steps":[],"ask":"请提供订单号"}。
5. 只有目标里的**主要动作**没有任何工具能完成时（取消订单、改地址、催发货），
   才返回 {"steps":[],"ask":"..."}。
   如果只是其中一个小问题答不了，其余部分照常查，最后在回答里说明哪一点查不到。
   例：「我要退货，你们总部在哪」——退货政策照查，总部查不到就说查不到，不要整条放弃。
"""

SYNTH_SYSTEM = """你是售后助手。根据下面的执行结果，用不超过 60 字回答用户。
只用一个事实来源，结果之间不矛盾时直接给结论；拿不到结果就直说"查不到"，不要编。
末尾用括号标注依据的工具或资料名。"""


def _chat(messages, temperature=0):
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    r = client.chat.completions.create(model="deepseek-flash", messages=messages, temperature=temperature)
    return r.choices[0].message.content


def _parse_json(text: str) -> dict:
    """模型偶尔会加 ```json 包裹，剥掉再解析。解析失败就返回空计划，不让它崩。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text[4:] if text.startswith("json") else text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"steps": [], "_parse_error": text[:200]}


def make_plan(goal: str, mock: bool = False) -> dict:
    """返回 {"steps": [...], "ask": "..."}。ask 非空表示「办不到或要反问」。"""
    if mock:
        return {"steps": MOCK_PLAN, "ask": ""}
    raw = _chat([
        {"role": "system", "content": PLAN_SYSTEM},
        {"role": "user", "content": f"目标：{goal}"},
    ])
    d = _parse_json(raw)
    return {"steps": d.get("steps", []), "ask": d.get("ask", "")}


def repair_step(goal: str, step: dict, error: str, done: list, mock: bool = False) -> dict:
    """只修这一步。把错误原样告诉模型，让它改参数或换工具。"""
    if mock:
        return {"tool": "get_order", "args": {"order_id": "A1001"}, "why": "改对订单号"}
    ctx = json.dumps(done, ensure_ascii=False)[-600:]
    raw = _chat([
        {"role": "system", "content": PLAN_SYSTEM},
        {"role": "user", "content": (
            f"目标：{goal}\n已完成的步骤结果：{ctx}\n"
            f"这一步失败了：{json.dumps(step, ensure_ascii=False)}\n工具返回：{error}\n"
            "只给修正后的这一步，格式同 JSON，steps 里只放 1 步。"
        )},
    ])
    steps = _parse_json(raw).get("steps", [])
    return steps[0] if steps else step


def call_tool(step: dict) -> str:
    fn = TOOLS.get(step.get("tool", ""))
    if not fn:
        return f"未知工具：{step.get('tool')}"
    try:
        return str(fn(**step.get("args", {})))
    except TypeError as e:
        return f"参数不对：{e}"


def synthesize(goal: str, records: list, mock: bool = False) -> str:
    if mock:
        return MOCK_ANSWER
    body = "\n".join(f"{i}. {r['tool']}({r['args']}) -> {r['result'][:200]}" for i, r in enumerate(records, 1))
    if not records:
        return "没有可用的执行结果，无法回答。"
    return _chat([
        {"role": "system", "content": SYNTH_SYSTEM},
        {"role": "user", "content": f"用户目标：{goal}\n\n执行结果：\n{body}"},
    ])


EXPR_SYSTEM = """你只做一件事：把用户要算的钱写成一个算术表达式。

规则：
1. 只输出表达式本身。不要等号，不要结果，不要中文，不要解释。
2. 数字只能来自【已知数字】或【目标】里出现过的数。
3. 减法算"能拿回多少"，加法算"一共"。
例：299-12"""

CALC_HINTS = ("多少", "一共", "合计", "差额", "还剩", "拿回", "折")


def want_calc(goal: str) -> bool:
    return any(h in goal for h in CALC_HINTS)


def make_expr(goal: str, records: list) -> str:
    """判断"要不要算"由代码做（want_calc），"怎么算"交给模型——各干各擅长的。"""
    known = " ".join(r["result"] for r in records)
    raw = _chat([
        {"role": "system", "content": EXPR_SYSTEM},
        {"role": "user", "content": f"目标：{goal}\n已知数字：{known[:500]}"},
    ]).strip()
    raw = raw.split("=")[0].replace("（", "(").replace("）", ")")
    return re.sub(r"[^0-9+\-*/(). ]", "", raw).strip()


def run(goal: str, mock: bool = False, max_repair: int = 2, verbose: bool = True) -> dict:
    pd = make_plan(goal, mock=mock)
    plan, ask = pd["steps"], pd["ask"]
    if verbose:
        print(f"计划：{len(plan)} 步")
        for i, s in enumerate(plan, 1):
            print(f"  {i}. {s.get('tool')}({json.dumps(s.get('args', {}), ensure_ascii=False)})  — {s.get('why', '')}")
    if not plan:
        if ask:
            return {"goal": goal, "ok": True, "records": [], "answer": ask, "steps": 0, "repairs": 0}
        return {"goal": goal, "ok": False, "reason": "拆解失败：模型既没给步骤也没给反问",
                "records": [], "answer": "", "steps": 0, "repairs": 0}

    records, repairs = [], 0
    for i, step in enumerate(plan, 1):
        result = call_tool(step)
        if verbose:
            print(f"\n[{i}] {step.get('tool')} -> {result[:80]}")

        if is_error(result) and repairs < max_repair:
            repairs += 1
            if verbose:
                print(f"     ! 失败，重规划第 {repairs} 次")
            fixed = repair_step(goal, step, result, records, mock=mock)
            result = call_tool(fixed)
            step = fixed
            if verbose:
                print(f"     修好后 -> {result[:80]}")

        records.append({"step": i, "tool": step.get("tool"), "args": step.get("args", {}), "result": result})

    # ---- 确定性注入：目标明显要算钱、但计划里没算，就补一步。
    # 模型对"这算不算算术题"判断不稳（实测同一 prompt 三次结果不同），
    # 那就把这个判断从模型手里拿走，只让它填表达式。
    used = [r["tool"] for r in records]
    if not mock and "calc" not in used and want_calc(goal) and records:
        expr = make_expr(goal, records)
        if expr:
            val = str(TOOLS["calc"](expr))
            records.append({"step": len(records) + 1, "tool": "calc",
                            "args": {"expr": expr}, "result": val, "_forced": True})
            if verbose:
                print(f"[代码补的] calc({expr}) -> {val}")

    answer = synthesize(goal, records, mock=mock)
    ok = all(not is_error(r["result"]) for r in records) and bool(answer)
    return {"goal": goal, "ok": ok, "records": records, "answer": answer, "repairs": repairs,
            "steps": len(plan)}


# ---------------------------------------------------------------- 假模型（离线演示）
MOCK_PLAN = [
    {"tool": "get_order", "args": {"order_id": "B9999"}, "why": "先查订单状态"},          # 故意写错，演示修复
    {"tool": "search_kb", "args": {"query": "退货 运费"}, "why": "查运费谁承担"},
    {"tool": "calc", "args": {"expr": "299"}, "why": "确认退款金额"},
]
MOCK_ANSWER = "订单 A1001 已签收，金额 299 元。质量问题退货运费由本店承担，退款 3 个工作日原路退回。（get_order、退换货）"
