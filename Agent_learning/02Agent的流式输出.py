from langchain.agents import create_agent
from langchain_community.chat_models import ChatTongyi
from langchain_core.tools import tool
from langchain_core.messages import AIMessage
from config import chat_model_name
from dotenv import load_dotenv
load_dotenv()

@tool(description="获取股价，传入股票名称，返回字符串信息")
def get_price(name:str) ->str:
    return f"股票{name}的价格是200元"

@tool(description="获取股票信息，传入股票名称，返回字符串信息")
def get_info(name:str)->str:
    return f"股票{name}是一家A股上市公司，专注于市场营销"

agent = create_agent(
    model = ChatTongyi(model=chat_model_name),
    tools = [get_info,get_price],
    system_prompt="你是一个AI智能助手，可以回答股票相关信息，请告知我思考过程"
    "让我知道你为什么调用某个工具"
)

for chunk in agent.stream(
    {"messages":[{"role":"user","content":"哇哈哈股价多少，并介绍一下"}]},
    stream_mode="values"
):
    print("=== 当前消息列表 ===")
    for msg in chunk["messages"]:
        print(f"{type(msg).__name__}: {msg.content}")
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"  工具调用: {[tc['name'] for tc in msg.tool_calls]}")
    print("---")
