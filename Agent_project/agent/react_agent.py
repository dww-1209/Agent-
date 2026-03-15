import os,sys

# 获取 Agent_project 目录的绝对路径
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 添加 Agent_project 到 sys.path
sys.path.insert(0, project_path)

from langchain.agents import create_agent
from model.factory import chat_model
from utils.prompts_loader import load_system_prompts
from agent.tools.agent_tools import*
from agent.tools.middleware import monitor_tool,log_before_model,report_prompt_switch
class React_agent():
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompts(),
            tools=[rag_summarize,get_weather,get_user_loaction,get_user_id,get_current_month,fetch_external_data,fill_context_for_report],
            middleware=[monitor_tool,log_before_model,report_prompt_switch]
        )

    def excute_stream(self,query:str):
        input_dict = {
            "messages":[
                {"role":"user","content":query}
            ]
        }

        #第三个参数context就是上下文runtime的信息，也就是我们要做的提示词切换的标记
        for chunk in self.agent.stream(input_dict,stream_mode="values",context={"report":False}):
            latest_message = chunk["messages"][-1]
            if latest_message.content:
                yield latest_message.content.strip()+"\n"

if __name__ == "__main__":
    agent = React_agent()
    for chunk in agent.excute_stream("扫地机器人在我所在的地区的气温下，如何保养"):
        print(chunk,end="",flush=True)