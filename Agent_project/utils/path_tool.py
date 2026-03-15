"""
为整个工程提供统一的绝对路径
"""
import os

def get_project_root()->str:
    current_root = os.path.dirname(os.path.abspath(__file__)) #获取当前文件夹的绝对路径
    #获取项目目录：
    project_root = os.path.dirname(current_root)

    return project_root

def get_abs_path(relative_path:str) -> str :
    """
    接收相对路径，返回文件绝对路径
    """
    project_root = get_project_root()

    return os.path.join(project_root,relative_path)
