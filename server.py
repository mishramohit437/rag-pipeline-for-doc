from typing import Annotated,TypedDict,Optional
from langgraph.graph import StateGraph,add_messages,START,END
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import MemorySaver
from uuid import uuid4
from langchain_core.messages import AIMessage,HumanMessage,ToolMessage
import json
import asyncio

load_dotenv()

llm = ChatOpenAI(model="gpt-4o")

searchTool = TavilySearch(max_result=5)

tools = [searchTool]

memory = MemorySaver()

llm_with_tools = llm.bind_tools(tools=tools)

class State(TypedDict):
    messages:Annotated[list,add_messages]


async def model(state:State):
    result = await llm_with_tools.ainvoke(state["messages"])
    return {
        "messages":[result]
    }

async def tools_router(state:State):
    last_message = state["messages"][-1]

    if(hasattr(last_message,"tool_calls") and len(last_message.tool_calls) > 0):
        return "tool_node"
    else:
        return END
    
async def tool_node(state:State):
    tool_calls = state["messages"][-1].tool_calls

    tool_messages=[]

    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]
        if(tool_name == "tavily_search"):
            search_results = await searchTool.ainvoke(tool_args)
            tool_message = ToolMessage(
                content=str(search_results),
                tool_call_id=tool_id,
                name=tool_name
            )
            tool_messages.append(tool_message)
    return {
        "messages":tool_messages
    } 

graph_builder = StateGraph(State)

graph_builder.add_node("tool_node",tool_node)
graph_builder.add_node("model",model)

graph_builder.set_entry_point("model")
graph_builder.add_conditional_edges("model",tools_router)
graph_builder.add_edge("tool_node","model")

app = graph_builder.compile(checkpointer=memory,)

config = {
    "configurable":{
        "thread_id": 5
    }
}

async def main():
    response = await app.ainvoke({
        "messages": [HumanMessage(content="What is wheather in Noida")]
    }, config=config)
    messages = response["messages"]
    if messages:
        print(messages[-1].content)

if __name__ == "__main__":
    asyncio.run(main())

