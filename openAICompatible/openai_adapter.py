import json
import uuid
import time
import logging
from typing import Dict, List, Any, Optional
from config import Config

logger = logging.getLogger(__name__)


class OpenAIAdapter:
    """OpenAI格式转换适配器"""
    
    
    @staticmethod
    def convert_to_dashscope_format(openai_request: Dict[str, Any]) -> Dict[str, Any]:
        """
        将OpenAI请求格式转换为dashscope格式
        
        Args:
            openai_request: OpenAI格式的请求
            
        Returns:
            dashscope格式的请求
        """
        messages = openai_request.get("messages", [])
        
        # 构建dashscope消息格式
        dashscope_messages = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            
            # 角色映射
            if role == "system":
                dashscope_role = "system"
            elif role == "user":
                dashscope_role = "user"
            elif role == "assistant":
                dashscope_role = "assistant"
            else:
                dashscope_role = "user"  # 默认映射
                
            dashscope_messages.append({
                "role": dashscope_role,
                "content": content
            })
        
        # 获取模型名称
        model_name = openai_request.get("model", Config.DEFAULT_MODEL)
        original_model = model_name  # 保存原始值用于日志
        
        # 验证模型是否支持（验证方法会自动清理模型名称）
        if not Config.validate_model(model_name):
            # 获取清理后的模型名称
            cleaned_model = model_name.strip()
            logger.warning(f"请求的模型 ##{original_model}## (清理后: '{cleaned_model}') 不在支持的列表中，使用默认模型 {Config.DEFAULT_MODEL}")
            model_name = Config.DEFAULT_MODEL
        else:
            # 使用清理后的模型名称
            model_name = model_name.strip()
        
        # 构建dashscope请求
        dashscope_request = {
            "model": model_name,
            "messages": dashscope_messages,
            "stream": openai_request.get("stream", False)
        }
        
        # 添加可选参数
        optional_params = ["temperature", "top_p", "max_tokens", "stop"]
        for param in optional_params:
            if param in openai_request:
                dashscope_request[param] = openai_request[param]
                
        return dashscope_request
    
    @staticmethod
    def convert_to_openai_format(
        dashscope_response: Dict[str, Any], 
        request_id: str = None,
        model: str = None
    ) -> Dict[str, Any]:
        """
        将dashscope响应格式转换为OpenAI格式
        
        Args:
            dashscope_response: dashscope格式的响应
            request_id: 请求ID
            model: 模型名称
            
        Returns:
            OpenAI格式的响应
        """
        if not request_id:
            request_id = f"chatcmpl-{uuid.uuid4().hex}"
            
        if not model:
            model = Config.DEFAULT_MODEL
            
        # 提取响应内容
        try:
            if "output" in dashscope_response:
                # 非流式响应
                choices = dashscope_response["output"].get("choices", [])
                if choices:
                    message = choices[0].get("message", {})
                    content = message.get("content", "")
                    reasoning_content = message.get("reasoning_content", "")
                    
                    return {
                        "id": request_id,
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": content
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": dashscope_response.get("usage", {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0
                        }),
                        "reasoning_content": reasoning_content
                    }
                    
            else:
                # 流式响应块
                choices = dashscope_response.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    content = delta.get("content", "")
                    reasoning_content = delta.get("reasoning_content", "")
                    
                    # 对于流式响应，返回包含reasoning_content的完整delta对象
                    delta_data = {
                        "role": "assistant",
                        "content": content
                    }
                    if reasoning_content:
                        delta_data["reasoning_content"] = reasoning_content
                    
                    return {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": delta_data,
                            "finish_reason": None
                        }]
                    }
        except (KeyError, IndexError, AttributeError) as e:
            logger.error(f"响应解析失败: {str(e)}")
            # 如果解析失败，返回错误响应
            return {
                "id": request_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "抱歉，响应解析出现错误"
                    },
                    "finish_reason": "stop"
                }],
                "error": str(e)
            }
            
        # 默认空响应
        return {
            "id": request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": []
        }
    
    @staticmethod
    def create_error_response(error_message: str, request_id: str = None, error_type: str = "invalid_request_error", error_code: str = "400") -> Dict[str, Any]:
        """创建错误响应"""
        if not request_id:
            request_id = f"chatcmpl-{uuid.uuid4().hex}"
            
        return {
            "error": {
                "message": error_message,
                "type": error_type,
                "param": "model",
                "code": error_code
            },
            "id": request_id,
            "object": "chat.completion"
        }
    
    @staticmethod
    def create_models_response() -> Dict[str, Any]:
        """创建模型列表响应"""
        models = []
        for model_id in Config.SUPPORTED_MODELS:
            models.append({
                "id": model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "dashscope",
                "permission": [],
                "root": model_id,
                "parent": None
            })
            
        return {
            "object": "list",
            "data": models
        }
