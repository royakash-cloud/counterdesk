"""Milestone 5: test the stock MCP server with an in-memory client (no network, no subprocess)."""
import asyncio
import logging

from fastmcp import Client

from counterdesk.stock_server import current_date, mcp

QUERIES = ["paracetamol", "Alprazolam 0.5mg", "insulin", "amlodipine", "paracetmol", "aspirin"]


def show(report: dict):
    print(f"\ncheck_stock({report['query']!r})   found: {report['found']}")
    for p in report["products"]:
        print(f"  {p['name']}  [{p['category']}]  sellable: {p['sellable_qty']}")
        for b in p["batches"]:
            print(f"     {b['batch']}  exp {b['expiry']}  qty {b['qty']:>3}  {b['status']}")
        for n in p["notes"]:
            print(f"     note: {n}")
    if report["suggestions"]:
        print(f"  did you mean: {', '.join(report['suggestions'])}")


async def main():
    print(f"Checked on: {current_date()}")
    async with Client(mcp) as client:
        tools = await client.list_tools()
        templates = await client.list_resource_templates()
        print("tools:    ", [t.name for t in tools])
        print("resources:", [t.uri_template for t in templates])

        for q in QUERIES:
            result = await client.call_tool("check_stock", {"name": q})
            show(result.data)

        sop = await client.read_resource("sop://SOP-05")
        print("\nread_resource('sop://SOP-05'):")
        print(sop[0].text[:400] + " ...")

        logging.getLogger("fastmcp").setLevel(logging.CRITICAL)  # hide the server-side traceback
        try:
            await client.read_resource("sop://SOP-99")
        except Exception as e:
            print(f"\nread_resource('sop://SOP-99') -> {type(e).__name__}: {e}")


if __name__ == "__main__":
    asyncio.run(main())