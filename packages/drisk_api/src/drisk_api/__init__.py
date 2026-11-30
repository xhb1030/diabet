"""drisk-api：服务包，只依赖 core，不导入训练代码。"""
from .api import create_app, PredictRequest

__all__ = ["create_app", "PredictRequest"]
