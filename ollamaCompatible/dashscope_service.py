import json
import logging
import uuid
from datetime import datetime
from typing import Dict, List, Any, Generator, Optional
import dashscope
from dashscope import Generation
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import requests

logger = logging.getLogger(__name__)


class DashScopeService:
    """DashScope服务封装类"""
    
    def __init__(self, api_key: str):
        """
        初始化DashScope服务
        
        Args:
            api_key: DashScope API密钥
        """
        self.api_key = api_key
        dashscope.api_key = api_key
        
        # 模型配置
        self.MODEL_CONFIGS = {
            "qwen3-235b-a22b-thinking-2507": {
                "incremental_output": False,
                "enable_search": False
            },
            "qwen3-235b-a22b-instruct-2507": {
                "incremental_output": True,
                "enable_search": False
            },
            "qwen3-coder-480b-a35b-instruct": {
                "enable_search": False
            },
            "deepseek-r1-0528": {
                "enable_search": False
            },
            "deepseek-v3.1": {
                "enable_search": False
            },
            "deepseek-r1": {
                "enable_search": False
            },
            "qwen-turbo": {
                "enable_search": True,
                "enable_thinking": False
            },
            "qwen-plus": {
                "enable_search": True,
                "enable_thinking": False
            },
            "qwen-max": {
                "enable_search": True,
                "enable_thinking": True
            }
        }
    
    def chat_completion(
        self, 
        messages: List[Dict[str, str]], 
        model: str = "qwen-plus",
        stream: bool = False,
        temperature: float = 0.7,
        request_id: str = None,  # 添加请求ID参数
        **kwargs
    ) -> Generator[Dict[str, Any], None, None]:
        """
        聊天补全接口
        
        Args:
            messages: 消息列表
            model: 模型名称
            stream: 是否流式输出
            request_id: 请求追踪ID
            temperature: 温度参数
        **kwargs: 其他参数
            
        Yields:
            响应块
        """
        # 如果没有传入请求ID，则生成一个
        if not request_id:
            request_id = str(uuid.uuid4())[:8]
            
        logger.info(f"[{request_id}] 调用DashScope API - 模型: {model}, 流式: {stream}")
        
        try:
            # 获取模型配置
            model_config = self.MODEL_CONFIGS.get(model, {})
            
            # 构建请求参数
            request_params = {
                "model": model,
                "messages": messages,
                "stream": stream,
                "temperature": temperature,
                "result_format": 'message'
            }
            
            # 添加超时参数
            request_params["timeout"] = 300  # 设置300秒超时
            
            # 添加模型特定配置
            if "enable_search" in model_config:
                request_params["enable_search"] = model_config["enable_search"]
                if model_config["enable_search"]:
                    request_params["search_options"] = {
                        "forced_search": True,
                        "enable_source": True,
                        "enable_citation": True,
                        "citation_format": " [来源：<number>] ",
                        "search_strategy": "turbo",
                    }
            
            if "enable_thinking" in model_config:
                request_params["enable_thinking"] = model_config["enable_thinking"]
            
            if "incremental_output" in model_config:
                request_params["incremental_output"] = model_config["incremental_output"]
            
            # 添加其他可选参数
            optional_params = ["top_p", "max_tokens", "stop"]
            for param in optional_params:
                if param in kwargs:
                    request_params[param] = kwargs[param]
            
            # 已在上方记录请求信息，此处移除重复日志
            
            # 记录API请求详情
            safe_request_params = request_params.copy()
            if "api_key" in safe_request_params:
                safe_request_params["api_key"] = "[FILTERED]"
            logger.debug(f"[{request_id}] API请求参数: {json.dumps(safe_request_params, ensure_ascii=False)}")
            
            request_params["incremental_output"] = True
            request_params["enable_search"] = False
            request_params["enable_thinking"] = True

            # 调用DashScope API（带重试机制）
            response = self._call_api_with_retry(request_params)
            
            # 对于流式响应，跳过整体验证（因为它是生成器）
            if not stream:
                # 添加API响应验证
                valid, validation_msg = self._validate_api_response(response)
                if not valid:
                    logger.error(f"[{request_id}] API响应验证失败: {validation_msg}")
                    yield {
                        "error": {
                            "message": f"API响应无效: {validation_msg}",
                            "type": "api_validation_error",
                            "code": 500
                        }
                    }
                    return
                
                # 记录API响应状态
                status_code = response.status_code if hasattr(response, 'status_code') else response.code
                logger.debug(f"[{request_id}] API响应状态: {status_code}")
            else:
                logger.debug(f"[{request_id}] 流式响应，跳过整体验证")
            
            # 处理响应
            if stream:
                yield from self._handle_stream_response(response, model, request_id)
            else:
                yield from self._handle_normal_response(response, model, request_id)
                
        except (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError) as e:
            logger.error(f"[{request_id}] 网络连接失败: {str(e)}")
            yield {
                "error": {
                    "message": "网络连接超时，请检查网络设置",
                    "type": "network_error",
                    "code": 503
                }
            }
        except Exception as e:
            logger.error(f"[{request_id}] API调用失败: {str(e)}")
            yield {
                "error": {
                    "message": f"API调用失败: {str(e)}",
                    "type": "api_error",
                    "code": 500
                }
            }
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((
            requests.exceptions.ConnectTimeout,
            requests.exceptions.ConnectionError
        ))
    )
    def _call_api_with_retry(self, params):
        """带重试机制的API调用"""
        return Generation.call(**params)
        
    def _handle_stream_response(self, response, model: str, request_id: str) -> Generator[Dict[str, Any], None, None]:
        """处理流式响应"""
        try:
            for chunk in response:
                # 添加响应类型检查
                if not hasattr(chunk, 'status_code'):
                    logger.error(f"[{request_id}] 无效的流式响应块类型: {type(chunk)}")
                    yield {
                        "error": {
                            "message": "无效的API响应格式",
                            "type": "api_error",
                            "code": 500
                        }
                    }
                    return

                if chunk.status_code != 200:
                    # 记录完整的错误信息
                    error_detail = f"{chunk.code}: {chunk.message}" if hasattr(chunk, 'message') else str(chunk)
                    logger.error(f"[{request_id}] API错误响应: {error_detail}")
                    yield {
                        "error": {
                            "message": f"API错误: {chunk.status_code} - {error_detail}",
                            "type": "api_error",
                            "code": chunk.status_code
                        }
                    }
                    return
                    
                try:
                    # 提取增量内容
                    message_dict = chunk.output.choices[0]['message']
                    content = message_dict.get('content', '')
                    thinking = message_dict.get('reasoning_content', '')  # 新增thinking提取
                    
                    # 构建符合Ollama API的响应块
                    response_chunk = {
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "content": content,
                                "reasoning_content": thinking  # 传递thinking字段
                            }
                        }]
                    }
                    
                    yield response_chunk
                    
                except (AttributeError, IndexError, KeyError, TypeError) as e:
                    logger.warning(f"Failed to parse stream response chunk: {str(e)}")
                    continue
        except Exception as e:
            logger.exception(f"[{request_id}] 流式处理异常: {str(e)}")
            yield {
                "error": {
                    "message": f"流式处理失败: {str(e)}",
                    "type": "stream_processing_error",
                    "code": 500
                }
            }
        
    def _validate_api_response(self, response):
        """验证API响应是否有效（仅用于非流式响应）"""
        if not response:
            return False, "空响应"
        if hasattr(response, 'status_code') and response.status_code != 200:
            return False, f"HTTP错误: {response.status_code}"
        if hasattr(response, 'code') and response.code != 200:
            return False, f"API错误: {response.code}"
        return True, ""
    
    def _handle_normal_response(self, response, model: str, request_id: str) -> Generator[Dict[str, Any], None, None]:
        """处理非流式响应"""
        valid, validation_msg = self._validate_api_response(response)
        if not valid:
            logger.error(f"[{request_id}] API响应验证失败: {validation_msg}")
            yield {
                "error": {
                    "message": f"API响应无效: {validation_msg}",
                    "type": "api_validation_error",
                    "code": 500
                }
            }
            return
        
        try:
            # 提取响应内容
            output = response.output
            choices = output.choices
            usage = output.usage
            
            if choices:
                message = choices[0].message
                reasoning_content = message.get('reasoning_content', '')
                content = message.get('content', '')
                
                yield {
                    "output": {
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": content,
                                "reasoning_content": reasoning_content
                            }
                        }],
                        "usage": usage
                    }
                }
            else:
                yield {
                    "error": {
                        "message": "API返回空响应",
                        "type": "empty_response",
                        "code": 500
                    }
                }
                
        except (AttributeError, IndexError, KeyError, TypeError) as e:
            logger.error(f"Failed to parse normal response: {str(e)}")
            yield {
                "error": {
                    "message": f"响应解析失败: {str(e)}",
                    "type": "parse_error",
                    "code": 500
                }
            }
    
    def validate_api_key(self) -> bool:
        """验证API密钥是否有效"""
        try:
            # 尝试调用一个简单的API来验证密钥
            test_response = Generation.call(
                model="qwen-turbo",
                messages=[{"role": "user", "content": "Hello"}],
                stream=False
            )
            return test_response.status_code == 200
        except:
            return False
    
    def get_available_models(self) -> List[str]:
        """获取可用的模型列表"""
        return list(self.MODEL_CONFIGS.keys())
