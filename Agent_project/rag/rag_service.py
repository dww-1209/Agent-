"""
总结服务类：用户提问，
搜索参控资料，将提问和参考资料提交给模型，让模型总结回复
"""
import sys
import os

# 获取 Agent_project 目录的绝对路径
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 添加 Agent_project 到 sys.path
sys.path.insert(0, project_path)

from model.factory import chat_model
from utils.prompts_loader import load_rag_prompts
from rag.vector_store import VectorStoreService
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
class RagSummarizeService(object):
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        self.prompt_text = load_rag_prompts()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.model = chat_model
        self.chain = self._init_chain()

    def _init_chain(self):
        chain = self.prompt_template | self.model | StrOutputParser()
        return chain
    
    def retriever_douc(self,query:str) ->list[Document]:
        return self.retriever.invoke(query)

    def rag_summarize(self,query:str)->str:

        context_docs = self.retriever_douc(query)

        context = "" 
        counter = 0
        for doc in context_docs:
            counter+=1
            context+=f"[参考资料({counter})]:{doc.page_content}|参考原数据：{doc.metadata}\n"
        return self.chain.invoke(
            {
                "input":query,
                "context":context,
            }
        )
    
if __name__ =="__main__":
    rag_service = RagSummarizeService()
    print(rag_service.rag_summarize("小户型适合哪些扫地机器人"))

