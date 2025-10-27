import logging
from datetime import datetime
from typing import Dict, List, Any
from config import Config

logger = logging.getLogger(__name__)

class OllamaAdapter:
    """Ollama格式转换适配器"""
    
    @staticmethod
    def convert_to_dashscope_format(ollama_request: Dict[str, Any]) -> Dict[str, Any]:
        """
        将Ollama请求格式转换为dashscope格式
        
        Args:
            ollama_request: Ollama格式的请求
            
        Returns:
            dashscope格式的请求
        """
        messages = ollama_request.get("messages", [])
        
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
        model_name = ollama_request.get("model", Config.DEFAULT_MODEL)
        original_model = model_name  # 保存原始值用于日志
        
        # 验证模型是否支持
        if not Config.validate_model(model_name):
            logger.warning(f"请求的模型 '{original_model}' 不在支持的列表中，使用默认模型 '{Config.DEFAULT_MODEL}'")
            model_name = Config.DEFAULT_MODEL
        else:
            # 使用清理后的模型名称
            model_name = model_name.strip()
        
        # 构建dashscope请求
        dashscope_request = {
            "model": model_name,
            "messages": dashscope_messages,
            "stream": ollama_request.get("stream", False)
        }
        
        # 添加可选参数
        options = ollama_request.get("options", {})
        for param in ["temperature", "top_p", "max_tokens", "stop"]:
            if param in options:
                dashscope_request[param] = options[param]
        
        return dashscope_request

    @staticmethod
    def convert_to_ollama_format(
        dashscope_response: Dict[str, Any], 
        model: str = None,
        is_final_chunk: bool = False,
        content_type: str = "content",  # 内容类型：content/thinking
        metrics: Dict[str, Any] = None  # 性能指标
    ) -> Dict[str, Any]:
        """
        将dashscope响应格式转换为Ollama格式
        
        Args:
            dashscope_response: dashscope格式的响应
            model: 模型名称
            is_final_chunk: 是否为流式响应的最后一块
            content_type: 内容类型（content/thinking）
            metrics: 性能指标
            
        Returns:
            Ollama格式的响应
        """
        if not model:
            model = Config.DEFAULT_MODEL
        
        # 生成ISO 8601格式时间戳（含时区）
        timestamp = datetime.now().isoformat(timespec='microseconds') + 'Z'
        
        # 默认性能指标
        if metrics is None:
            metrics = {
                "total_duration": 0,
                "load_duration": 0,
                "prompt_eval_count": 0,
                "prompt_eval_duration": 0,
                "eval_count": 0,
                "eval_duration": 0
            }
        
        try:
            # 处理流式响应（中间块）
            if "choices" in dashscope_response and not ("output" in dashscope_response):
                choices = dashscope_response.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    content = delta.get("content", "")
                    thinking = delta.get("reasoning_content", "")
                    
                    # 基础响应结构
                    response = {
                        "model": model,
                        "created_at": timestamp,
                        "message": {
                            "role": "assistant"
                        },
                        "done": False
                    }
                    
                    # 根据内容类型设置字段
                    if content_type == "thinking" and thinking:
                        # 深度思考格式：content为空，thinking有值
                        response["message"]["content"] = ""
                        response["message"]["thinking"] = thinking
                    elif content_type == "content" and content:
                        # 正常回答格式：只有content字段
                        response["message"]["content"] = content
                    else:
                        # 空内容块
                        response["message"]["content"] = ""
                    
                    return response
            
            # 处理非流式响应或流式最后块
            if "output" in dashscope_response or is_final_chunk:
                content = ""
                thinking = ""
                
                # 从dashscope响应提取内容
                if "output" in dashscope_response:
                    choices = dashscope_response["output"].get("choices", [])
                    if choices:
                        message = choices[0].get("message", {})
                        content = message.get("content", "")
                        thinking = message.get("reasoning_content", "")
                
                # 结束响应格式
                response = {
                    "model": model,
                    "created_at": timestamp,
                    "message": {
                        "role": "assistant",
                        "content": content or ""  # 确保content字段存在
                    },
                    "done": True,
                    "done_reason": "stop",
                    **metrics
                }
                
                return response
                
        except (KeyError, IndexError, AttributeError) as e:
            logger.error(f"响应解析失败: {str(e)}")
            return OllamaAdapter.create_error_response(
                "抱歉，响应解析出现错误",
                "internal_error",
                "500"
            )
        
        # 默认空响应
        return {
            "model": model,
            "created_at": timestamp,
            "message": {
                "role": "assistant",
                "content": ""
            },
            "done": True
        }

    @staticmethod
    def create_error_response(error_message: str, error_type: str = "invalid_request_error", error_code: str = "400") -> Dict[str, Any]:
        """创建符合Ollama规范的错误响应"""
        return {
            "error": {
                "message": error_message,
                "type": error_type,
                "code": error_code
            }
        }

    @staticmethod
    def create_models_response() -> Dict[str, Any]:
        """创建符合Ollama官方规范的模型列表响应"""
        models = []
        for model_id in Config.SUPPORTED_MODELS:
            models.append({
                "id": model_id,
                "object": "model",
                "created": int(datetime.utcnow().timestamp()),
                "owned_by": "library",
                "permission": [],
                "root": model_id,
                "parent": None
            })
            
        return {"models": models}
        
    @staticmethod
    def create_ollama_tags_response() -> Dict[str, Any]:
        """创建符合Ollama标签规范的模型列表响应"""
        models = []
        for model_id in Config.SUPPORTED_MODELS:
            # 生成模型元数据（示例值）
            models.append({
                "name": model_id,
                "modified_at": datetime.now().isoformat(timespec='microseconds'),
                "size": 0,  # 实际应用中应从配置获取
                "digest": "unknown",  # 实际应用中应计算模型哈希
                "details": {
                    "format": "gguf",
                    "family": "llama",
                    "families": None,
                    "parameter_size": "7B" if "7b" in model_id.lower() else "13B",
                    "quantization_level": "Q4_0"
                }
            })
        return {"models": models}
