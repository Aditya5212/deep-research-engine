"""
Quick test script for the standalone Tavily MCP Server (HTTP).

Make sure the MCP server is running and TAVILY_API_KEY is set in .env.
"""

import asyncio
import os
from dotenv import load_dotenv
from fastmcp import Client

load_dotenv()

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8001/mcp")


def _print_header(title: str) -> None:
    print("=" * 60)
    print(title)
    print("=" * 60)


def _print_error(result: dict) -> None:
    if "error" in result:
        print(f"❌ Error: {result['error']}")


async def test_status(client: Client) -> None:
    _print_header("Testing Tavily Status")
    result = await client.read_resource("tavily://status")
    print(result)
    print()


async def test_search(client: Client) -> None:
    _print_header("Testing Tavily Search")

    if not os.getenv("TAVILY_API_KEY"):
        print("⚠️  TAVILY_API_KEY not set. Skipping search test.")
        return

    result = await client.call_tool(
        "tavily_search",
        {
            "query": "Python programming language",
            "max_results": 3,
            "search_depth": "basic",
        },
    )

    _print_error(result)
    print(f"✅ Search OK | results={len(result.get('results', []))}")
    if result.get("answer"):
        print(f"   Answer: {result['answer'][:100]}...")
    print()


async def test_extract(client: Client) -> None:
    _print_header("Testing Tavily Extract")

    if not os.getenv("TAVILY_API_KEY"):
        print("⚠️  TAVILY_API_KEY not set. Skipping extract test.")
        return

    result = await client.call_tool(
        "tavily_extract",
        {
            "urls": ["https://www.python.org/about/"],
            "output_format": "markdown",
            "extract_depth": "basic",
        },
    )

    _print_error(result)
    print(f"✅ Extract OK | urls={len(result.get('results', []))}")
    print()


async def test_research(client: Client) -> None:
    _print_header("Testing Tavily Research")

    if not os.getenv("TAVILY_API_KEY"):
        print("⚠️  TAVILY_API_KEY not set. Skipping research test.")
        return

    result = await client.call_tool(
        "tavily_research",
        {
            "input": "What is FastMCP and how does it work?",
            "model": "mini",
        },
    )

    _print_error(result)
    if result.get("content"):
        print(f"✅ Research OK | content_len={len(result['content'])}")
        print(f"   Preview: {result['content'][:150]}...")
    print()


async def main() -> None:
    print("\n🧪 Tavily MCP Server Test Suite\n")
    print(f"MCP_SERVER_URL={MCP_SERVER_URL}\n")

    async with Client(MCP_SERVER_URL) as client:
        await test_status(client)
        await test_search(client)
        await test_extract(client)
        await test_research(client)

    print("=" * 60)
    print("✅ Test suite completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
