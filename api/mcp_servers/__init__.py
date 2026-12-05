# step 3 code

import asyncio
from pathlib import Path

from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain.messages import HumanMessage

from app.core.config import get_settings
from app.llm.models import get_chat_model

# async def main() -> None:
#     async with MCPAdapter(target=Path("orders_server.py")) as mcp:
#         tools = {tool.name: tool for tool in await mcp.list_tools()} #dic comp
#         result = await tools["get_order"].ainvoke(input={"order_id":"scom20261001"}) #DML
#         print(result)

# async def main() ->None:
#     async with MCPAdapter(target=SERVER) as mcp:
#         tools = await mcp.list-tools()
#         for tool in tools:
#             print(tool.name)
    

# async def main() ->None:
#     async with MCPAdapter(target=SERVER) as mcp:
#         tools = {tool.name: tool for tool in await mcp.list_tools()} #dic comp
#         result = await tools["execute_sql"].ainvoke(input={"sql":"SELECT version()"}) #DML
#         print(result)



async def main() ->None:
    async with MCPAdapter(target=Path("orders_mcp_tools")) as mcp:
        orders_mcp_tools = await mcp.list_tools()
        agent = create_agent(
            model=get_chat_model(settings=get_settings()),
            tools=orders_mcp_tools,
            system_prompt=""
        )


        query = "where is my order scom20261001 "
        result = await agent.ainvoke(input={"messages": [HumanMessage(content=query)]})
        print(result["message"][-1].text)

        # for message in result ["message"]:
        #     print(message.pretty_print())

if __name__ == "__main__":
    asyncio.run(main=main())




if __name__ == "__main__":
    asyncio.run(main())