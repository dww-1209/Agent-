import sys
import os

# 获取 Agent_project 目录的绝对路径
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 添加 Agent_project 到 sys.path
sys.path.insert(0, project_path)
    

# 尝试导入
from utils.config_handler import chroma_conf

from langchain_chroma import Chroma
from utils.config_handler import chroma_conf
from utils.path_tool import get_abs_path
from model.factory import chat_model,embedding_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.file_reader import txt_loader,pdf_loader,listdir_with_allowed_type,get_file_md5_hex
from utils.log_handler import logger
from langchain_core.documents import Document

class VectorStoreService:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embedding_model,
            persist_directory=get_abs_path(chroma_conf['persist_directory'])
        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size = chroma_conf["chunk_size"],
            chunk_overlap = chroma_conf["chunk_overlap"],
            separators = chroma_conf["separators"],
            length_function = len,
        )

    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k":chroma_conf["k"]})
    
    def load_document(self):
        """
        从数据文件夹内读取数据文件，转为向量存入向量库.
        要计算文件的md5值做去重
        """
        def check_md5_hex(md5_for_check:str):
            if not os.path.exists(get_abs_path(chroma_conf["md5_hex_store"])):
                open(get_abs_path(chroma_conf["md5_hex_store"]),'w',encoding='utf-8').close()
                return False
            
            with open(get_abs_path(chroma_conf["md5_hex_store"]),'r',encoding='utf-8') as f:
                for line in f.readlines():
                    line = line.strip()
                    if line == md5_for_check:
                        return True
                return False
        
        def save_md5_hex(md5_for_check):
            with open(get_abs_path(chroma_conf["md5_hex_store"]),'a',encoding='utf-8') as f:
                f.write(md5_for_check +"\n")

        def get_file_documents(read_path:str):
            if read_path.endswith("txt"):
                return txt_loader(read_path)

            if read_path.endswith('pdf'):
                return pdf_loader(read_path)
            
            return []
    
        allowed_file_path = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"]),
        )
        
        for path in allowed_file_path:
            #获取文件md5
            md5_hex = get_file_md5_hex(path)

            if  check_md5_hex(md5_hex) :
                logger.info(f'[加载知识库]{path}内容已存在，跳过')
                continue
            try :
                documents:list[Document] = get_file_documents(path)

                if not documents:
                    logger.warning(f'[加载知识库]{path}内没有有效文本内容，跳过')
                    continue
                split_document:list[Document] = self.spliter.split_documents(documents)
                if not split_document:
                    logger.warning(f"[加载知识库]{path}分割后没有有效文本内容。跳过")
                    continue
                #将内容存入向量库
                self.vector_store.add_documents(split_document)

                #记录这个已经处理好的文件的md5值，避免重复加载
                save_md5_hex(md5_hex)
            except Exception as e :
                #exc_info 为True 会记录详细的报错堆栈，如果为flse，紧急炉报错信息本身
                logger.error(f"[加载知识库]{path}加载失败：{str(e)}",exc_info=True)

if __name__ =="__main__":
    vs = VectorStoreService()
    vs.load_document()
    retriever = vs.get_retriever()
    res = retriever.invoke("迷路")
    for r in res :
        print(r.page_content)
        print("*"*20)