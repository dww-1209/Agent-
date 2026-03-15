from langchain_community.chat_models import ChatTongyi
from langchain.agents import create_agent
from langchain_core.tools import tool
from dotenv import load_dotenv 
load_dotenv()

@tool(description="查询天气")
def get_weather()->str:
    return "sunny"
agent = create_agent(
    model=ChatTongyi(model="qwen3-max-2026-01-23"),
    tools=[get_weather],
    system_prompt="你是一个聊天助手，可以回答用户的问题"
)
res = agent.invoke(
    {
        "messages":[
            {"role":"user","content":"明天深圳的天气如何"}
        ]
    }
)
for msg in res["messages"]:
    print(type(msg).__name__,msg.content)