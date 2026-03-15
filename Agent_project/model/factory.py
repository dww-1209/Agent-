from abc import ABC,abstractmethod
from typing import Optional
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from utils.config_handler import rag_conf
from dotenv import load_dotenv
load_dotenv()
"""
这段代码通过“抽象类 + 工厂模式”来统一创建聊天模型和嵌入模型，使模型管理更加规范、可扩展。

首先，BaseModelFactory 继承 ABC（抽象基类），并使用 @abstractmethod 定义抽象方法 generator()。

这表示所有继承它的子类必须实现 generator 方法，否则类无法实例化。这样可以保证不同模型工厂拥有统一的接口。

ChatModelFactory 和 EmbeddingsFactory 分别实现 generator() 方法，用于创建具体模型实例（ChatTongyi 和 DashScopeEmbeddings）。

模型名称从 rag_conf 配置中读取，实现配置驱动，方便修改模型而无需改代码。

导入 Embeddings 和 BaseChatModel 父类是为了做类型约束，说明 generator 返回的对象必须是嵌入模型或聊天模型，IDE 也能提供更好的类型检查。

这种设计的好处是：当未来需要切换模型（如 OpenAI、Claude）或增加新模型时，只需修改或新增工厂类，其他代码无需改动，提高了系统的可扩展性和可维护性。
"""
class BaseModelFactory(ABC):
    @abstractmethod     #规定子类必须实现某个方法

    #返回对象的实例要么是嵌入模型：Embeddings是嵌入模型的父类
    #要么是chat模型：BaseChatModel 是chat模型的父类
    def generator(self) ->Optional[Embeddings | BaseChatModel]:
        pass

class ChatModelFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return ChatTongyi(model=rag_conf["chat_model_name"])
    
class EmbeddingsFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return DashScopeEmbeddings(model=rag_conf["embedding_model_name"])
    

chat_model = ChatModelFactory().generator()
embedding_model = EmbeddingsFactory().generator()