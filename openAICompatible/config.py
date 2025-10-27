import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class Config:
    """配置管理类"""
    
    # 默认配置
    DEFAULT_MODEL = "qwen-plus"
    DEFAULT_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
    
    # 支持的模型列表，与OpenAI模型对应
    SUPPORTED_MODELS = [
        "qwen-turbo",      # 对应 gpt-3.5-turbo
        "qwen-plus",       # 对应 gpt-4
        "qwen-max",        # 对应 gpt-4-turbo 和 claude-3系列
        "qwen3-coder-plus",
        "qwen3-coder-flash",
        "qwen3-coder-480b-a35b-instruct",
        "qwen3-235b-a22b-thinking-2507",
        "qwen3-next-80b-a3b-thinking",
        "deepseek-v3.2-exp",
        "deepseek-r1-0528",
        "deepseek-v3.1",
        "glm-4.6",
        "Moonshot-Kimi-K2-Instruct",
        "qwen-deep-research",
        "abab6.5s-chat",
        "llama2-7b-chat",
        "llama2-13b-chat",
        "llama2-70b-chat"
    ]
    
    # 确保模型名称没有前后空格
    SUPPORTED_MODELS = [model.strip() for model in SUPPORTED_MODELS]
    
    @classmethod
    def validate_api_key(cls, api_key: str) -> bool:
        """验证API密钥格式"""
        return api_key and len(api_key) > 10
    
    @classmethod
    def validate_model(cls, model_name: str) -> bool:
        """验证模型名称是否支持"""
        # 去除模型名称的前后空格
        cleaned_model = model_name.strip()
        # 记录原始模型名称和清理后的名称
        if cleaned_model != model_name:
            logger.debug(f"清理模型名称: '{model_name}' -> '{cleaned_model}'")
        return cleaned_model in cls.SUPPORTED_MODELS
