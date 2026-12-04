# /// script
# requires-python = ">=3.11"
# dependencies = ["langgraph>=1,<2", "langchain-mcp-adapters>=0.1,<1"]
# ///
"""Expose VisFunc to a LangGraph ToolNode through an MCP session. Run with uv."""

import argparse
import asyncio
import json

from langchain_core.messages import AIMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode


def visfunc_client(python):
    return MultiServerMCPClient({"visfunc": {
        "transport": "stdio", "command": python,
        "args": ["-I", "-m", "motionspec", "agent-mcp", "--no-images"],
    }})


async def check(python):
    async with visfunc_client(python).session("visfunc") as session:
        tools = await load_mcp_tools(session)
        call = {"name": "wait_for_settle", "id": "screen-check",
                "args": {"region": [0, 0, 16, 16], "expect_change_ms": 0, "timeout_ms": 800}}
        graph = StateGraph(MessagesState)
        graph.add_node("tools", ToolNode(tools))
        graph.add_edge(START, "tools")
        graph.add_edge("tools", END)
        result = await graph.compile().ainvoke({"messages": [AIMessage(content="", tool_calls=[call])]})
        message = result["messages"][-1]
        content = message.content
        receipt = json.loads(content if isinstance(content, str) else content[0]["text"])
        if message.status != "success" or receipt.get("state") not in {"unchanged", "settled"}:
            raise RuntimeError("LangGraph did not receive a valid screen observation")
        return {"tools": len(tools), "state": receipt["state"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, help="absolute path to the VisFunc interpreter")
    print(json.dumps(asyncio.run(check(parser.parse_args().python))))
