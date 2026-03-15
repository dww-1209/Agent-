#Langchain中内置了一些基础的中间件，中间件可以通过Hooks钩子来实现拦截


from langchain_community.chat_models.tongyi import ChatTongyi
from langchain.agents import create_agent,AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import tool
from langgraph.runtime import Runtime
from dotenv import load_dotenv 
load_dotenv()

@tool(description="查询天气,传入城市名称字符串，返回天气信息")
def get_weather(city:str)->str:
    return f"{city}天气：sunny"

##自定义中间件可以简单的使用装饰器来定义，共两类六种
"""
1.agent执行前
2.agent执行后
3.model执行前
4.model执行后
5.工具执行中
6.model执行中
"""

class Mymiddleware(AgentMiddleware):

    def before_agent(self,state:AgentState,runtime:Runtime):
        #agent执行前会调用这个函数，并传入state和runtime这两个参数
        print(f'[before agent] agent 启动，并附带{len(state["messages"])}')



    def after_agent(self,state:AgentState,runtime:Runtime):
        print(f'[after agent] agent 结束，并附带{len(state["messages"])}')


    def before_model(self,state:AgentState,runtime:Runtime):
        print(f'[before model] 模型即将调用，并附带{len(state["messages"])}')


    def after_model(self,state:AgentState,runtime:Runtime):
        print(f'[after model] 模型调用结束，并附带{len(state["messages"])}')


    def wrap_model_call(self,request,handler):
        print("模型调用了")
        return handler(request)

    def wrap_tool_call(self,request,handler):
        print(f"工具执行：{request.tool_call['name']}")
        print(f"工具执行传入参数：{request.tool_call['args']}")
        return  handler(request)
    

my_middleware = Mymiddleware()

agent = create_agent(
    model=ChatTongyi(model="qwen3-max-2026-01-23"),
    tools=[get_weather],
    middleware=[my_middleware],
    system_prompt="你是一个聊天助手，可以回答用户的问题"
)
# print(type(agent))
# print(agent.get_graph().draw_mermaid())



for chunk in agent.stream(
    {"messages":[{"role":"user","content":"深圳天气如何，如何穿衣？"}]},
    stream_mode="values"
):
    latest_message = chunk["messages"][-1]
    print(type(latest_message).__name__,latest_message.content)