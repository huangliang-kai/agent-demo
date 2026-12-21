r"""D6：Streamlit 界面——对话框 + 引用展示 + 4 个示例问题按钮。

跑法（在 D:\AgentDemo 目录下，用 streamlit 启动，不要直接 python app.py）：
    .venv\Scripts\streamlit.exe run app.py

链路：混合检索 retrieve_hybrid -> assemble_prompt 拼 prompt -> call_llm，界面只负责展示。
"""

import os

import streamlit as st

from hybrid_retrieval import retrieve_hybrid
from stage2_rag import assemble_prompt, call_llm

st.set_page_config(page_title="小满便利店 · 售后助手", page_icon="🛍️", layout="centered")
st.title("小满便利店 · 售后客服助手")
st.caption("混合检索（关键词 + 向量 + RRF）→ 拼 prompt → deepseek-flash；回答下方是程序生成的来源")

EXAMPLES = ["退款多久能到账", "能发顺丰吗", "东西不行了咋整", "你们老板叫什么名字"]


def answer(question: str):
    """走正式链路，返回 (回答文本, 来源列表)。"""
    hits = retrieve_hybrid(question, top_k=3)
    sources = []
    for _, c in hits:
        item = f"{c['source']}.md#{c['id'].split('#')[-1]}"
        if item not in sources:
            sources.append(item)
    if not os.environ.get("DEEPSEEK_API_KEY"):
        return "（未设置 DEEPSEEK_API_KEY，无法调用模型）", sources
    system, user = assemble_prompt(question, hits)
    ans = call_llm(system, user)
    # 拒答时来源置空：模型说"资料里没有"却还列来源，用户会觉得自相矛盾。
    # 只认兜底话术的固定说法，不能用宽泛的"没有"（"没有物流更新"会被误判成拒答）。
    if "资料里没有" in ans or "人工客服" in ans:
        return ans, []
    return ans, sources


if "messages" not in st.session_state:
    st.session_state.messages = []

# 4 个示例问题按钮（点击即当作提问）
cols = st.columns(4)
clicked = None
for col, q in zip(cols, EXAMPLES):
    if col.button(q):
        clicked = q

# 渲染历史消息
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            st.caption("来源：" + "、".join(m["sources"]))

# 输入框（或示例按钮）触发新一轮问答
question = st.chat_input("问点什么，比如：退款多久能到账") or clicked
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("检索 + 生成中…"):
            ans, srcs = answer(question)
        st.markdown(ans)
        if srcs:
            st.caption("来源：" + "、".join(srcs))
    st.session_state.messages.append({"role": "assistant", "content": ans, "sources": srcs})
