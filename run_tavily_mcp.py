"""
Tavily MCP Client Helper (HTTP)

This script talks to the standalone MCP server over HTTP and can list tools.

Usage:
    python run_tavily_mcp.py --list-tools
"""

import asyncio
import os
import sys

from dotenv import load_dotenv
from fastmcp import Client

load_dotenv()

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8001/mcp")


async def list_tools() -> None:
    async with Client(MCP_SERVER_URL) as client:
        tools = await client.list_tools()
        names = []
        for tool in tools:
            if isinstance(tool, dict):
                names.append(tool.get("name"))
            else:
                names.append(getattr(tool, "name", None))
        print("Available Tavily MCP Tools:")
        for name in names:
            print(f"- {name}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--list-tools":
        asyncio.run(list_tools())
        return

    print("Usage: python run_tavily_mcp.py --list-tools")
    print(f"MCP_SERVER_URL={MCP_SERVER_URL}")


if __name__ == "__main__":
    main()
