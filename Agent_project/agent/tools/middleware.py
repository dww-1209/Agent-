import os, sys
# 获取 Agent_project 目录的绝对路径
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
# 添加 Agent_project 到 sys.path
sys.path.insert(0, project_path)
from typing import Callable
from utils.prompts_loader import load_system_prompts, load_report_prompts
from langchain.agents import AgentState
from langchain.agents.middleware import  ModelRequest
from langchain.agents.middleware import dynamic_prompt, wrap_tool_call, before_model
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command
from utils.log_handler import logger


# 使用装饰器封装日志监控功能
@wrap_tool_call
def monitor_tool(request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command]) -> ToolMessage | Command:
    """
    监控工具调用过程并记录日志。
    request：ToolCallRequest 类型，封装了工具调用的相关信息，
    包括工具名称（tool_call['name']）和传入的参数（tool_call['args']）。
    
    handler：这是一个可调用对象（例如函数或方法），
    它将处理实际的工具执行逻辑，接受 ToolCallRequest 类型的输入
    并返回 ToolMessage 或 Command 类型的结果。
    """
    logger.info(f"[tool monitor]执行工具：{request.tool_call['name']}")
    logger.info(f"[tool monitor]传入参数：{request.tool_call['args']}")

    try:
        # 执行工具函数
        result = handler(request)
        logger.info(f"[tool monitor]工具{request.tool_call['name']}调用成功")

        # 如果工具名称是"fill_context_for_report"，则在runtime上下文中标记报告生成
        if request.tool_call['name'] == "fill_context_for_report":
            request.runtime.context["report"] = True

        return result
    except Exception as e:
        logger.error(f"工具{request.tool_call['name']}调用失败，原因：{str(e)}")
        raise e


# 使用装饰器封装模型前日志功能
@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> None:
    """
    在模型执行前输出日志，记录当前状态。
    """
    logger.info(f"[log_before_model]即将调用模型，带有{len(state['messages'])}条消息。")
    logger.debug(f"[log_before_model]{type(state['messages'][-1]).__name__} | {state['messages'][-1].content.strip()}")
    return None


# 使用装饰器动态切换提示词
@dynamic_prompt
def report_prompt_switch(request: ModelRequest) -> str:
    """
    动态切换提示词内容，根据上下文是否为报告生成场景，加载相应的提示词。
    """
    is_report = request.runtime.context.get("report", False)
    if is_report:
        return load_report_prompts()
    return load_system_prompts()


