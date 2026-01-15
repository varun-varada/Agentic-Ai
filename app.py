import streamlit as st
from langchain_core.messages import HumanMessage
from main import graph  

import uuid

st.set_page_config(page_title="Agentic AI Chat", page_icon="🤖")

st.title("🤖 Agentic-AI Chatbot ")


if "thread_id" not in st.session_state:
    # one conversation per browser tab/session
    st.session_state["thread_id"] = str(uuid.uuid4())

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []   # list of {"role": "user"/"assistant", "content": str}


# --- Show chat history ---
for msg in st.session_state["chat_history"]:
    with st.chat_message("user" if msg["role"] == "user" else "assistant"):
        st.markdown(msg["content"])


# --- Chat input ---
user_input = st.chat_input("Type your message...")

if user_input:
    # 1. show user message
    st.session_state["chat_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. call the graph with this new message, using same thread_id for memory
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = graph.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config={"configurable": {"thread_id": st.session_state["thread_id"]}},
            )

            # Last message from agent (includes tools usage, memory, etc.)
            last_msg = result["messages"][-1]
            # content may be str or list; handle str case directly
            assistant_text = last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content)

            st.markdown(assistant_text)

    # 3. save assistant reply to history
    st.session_state["chat_history"].append(
        {"role": "assistant", "content": assistant_text}
    )
