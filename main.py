from langchain_core.messages import AnyMessage, HumanMessage
from Tools import tool_node, tools
from typing import Annotated, TypedDict
from langgraph.graph import add_messages, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import MemorySaver
import os
from dotenv import load_dotenv

load_dotenv()

os.environ['GROQ_API_KEY'] = os.getenv('Groq_Api_key')
os.environ['GOOGLE_GENAI_API_KEY'] = os.getenv('Google_Api_key')
os.environ["LANGSMITH_TRACING"] = "true"
os.environ['LANGSMITH_API_KEY'] = os.getenv('LangSmith_Api_Key')

llm = init_chat_model("groq:moonshotai/kimi-k2-instruct")
# llm=init_chat_model("google_genai:gemini-2.5-flash",temperature=0)
llm_with_tools = llm.bind_tools(tools)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def tool_call(state: AgentState) -> AgentState:
    print("Agent started 🚀")
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(AgentState)

builder.add_node("tool_call", tool_call)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "tool_call")
builder.add_conditional_edges("tool_call", tools_condition)
builder.add_edge("tools", END)

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    result = graph.invoke(
        {"messages": [HumanMessage(content="Search best AI courses online")]}
    )
    print("\n🧠 Agent Response:\n", result["messages"][-1].content)
