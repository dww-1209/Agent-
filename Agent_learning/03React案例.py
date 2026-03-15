from langchain.agents import create_agent
from langchain_community.chat_models import ChatTongyi
from langchain_core.tools import tool
from langchain_core.messages import AIMessage
from config import chat_model_name
from dotenv import load_dotenv
load_dotenv()

@tool(description="获取身高，返回值是整数，单位cm")
def get_height() ->int:
    return 183

@tool(description="获取体重，返回证书，单位kg")
def get_weight()->int:
    return 80

agent = create_agent(
    model = ChatTongyi(model=chat_model_name),
    tools = [get_weight,get_height],
    system_prompt="""你是严格遵循ReAct框架的智能体，必须按照[思考->行动->观察->再思考]的流程解决问题，
    且**每轮仅能思考并调用一个工具**禁止单词调用多个工具.
    并告知我你的思考过程，工具调用的原因，按思考，行动，观察三个结构告知我

"""
)

for chunk in agent.stream(
    {"messages":[{"role":"user","content":"计算我的BMI"}]},
    stream_mode="values"
):
    latest_message = chunk["messages"][-1]
    print(latest_message.content)