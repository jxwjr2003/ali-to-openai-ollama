import json
import logging
import uuid
from datetime import datetime
from typing import Dict, List, Any, Generator, Optional
from pprint import pprint
import dashscope
from dashscope import Generation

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
        **kwargs
    ) -> Generator[Dict[str, Any], None, None]:
        """
        聊天补全接口
        
        Args:
            messages: 消息列表
            model: 模型名称
            stream: 是否流式输出
            temperature: 温度参数
            **kwargs: 其他参数
            
        Yields:
            响应块
        """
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
            
            request_params["incremental_output"] = True
            request_params["enable_search"] = False
            request_params["enable_thinking"] = True
            
            logger.info(f"Calling DashScope API with model: {model}, stream: {stream}")
            
            # 记录请求详情
            logger.info("\n━━━━ 请求信息 ━━━━")
            logger.info(f"Method: POST\nURL: {dashscope.base_http_api_url}")
            logger.info("Headers:")
            pprint({"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key[:3]}***"})
            logger.info("Body:")
            # pprint(request_params)
            
            
            # 调用DashScope API
            response = Generation.call(**request_params)
            
            # 处理响应
            if stream:
                yield from self._handle_stream_response(response, model)
            else:
                yield from self._handle_normal_response(response, model)
                
        except Exception as e:
            logger.error(f"DashScope API call failed: {str(e)}")
            logger.error("\n━━━━ 错误信息 ━━━━")
            logger.error(f"API调用失败: {str(e)}")
            yield {
                "error": {
                    "message": f"API调用失败: {str(e)}",
                    "type": "api_error",
                    "code": 500
                }
            }
    
    def _handle_stream_response(self, response, model: str) -> Generator[Dict[str, Any], None, None]:
        """处理流式响应"""
        # 注意：response 是一个生成器对象，不能直接访问 status_code
        # 每个响应块才是具有 status_code 的响应对象
        
        logger.info("\n━━━━ 流式响应开始 ━━━━")
        
        search_results = []
        
        for chunk in response:
            if chunk is None:
                continue
                
            if chunk.status_code != 200:
                yield {
                    "error": {
                        "message": f"API错误: {chunk.status_code} - {chunk.message}",
                        "type": "api_error",
                        "code": chunk.status_code
                    }
                }
                return
            
            try:
                # 提取消息内容
                message_dict = chunk.output.choices[0]['message']
                reasoning_content = message_dict.get('reasoning_content', '')
                content = message_dict.get('content', '')
                
                # 安全地收集搜索结果 - 只有在启用搜索时才处理
                model_config = self.MODEL_CONFIGS.get(model, {})
                if model_config.get("enable_search", False):
                    try:
                        # 使用getattr安全地访问search_info属性
                        search_info = getattr(chunk.output, 'search_info', None)
                        if search_info:
                            # 记录search_info的详细信息用于调试
                            logger.debug(f"search_info type: {type(search_info)}, value: {search_info}")
                            
                            # 检查search_info的类型，确保是字典
                            if isinstance(search_info, dict) and "search_results" in search_info:
                                search_results = search_info["search_results"]
                                logger.debug(f"Found search_results: {len(search_results)} items")
                            else:
                                # 如果search_info不是字典或者没有search_results，记录调试信息
                                logger.debug(f"Unexpected search_info format: {type(search_info)} - {search_info}")
                    except Exception as search_error:
                        # 如果search_info处理失败，记录详细的错误信息
                        error_type = type(search_error).__name__
                        error_msg = str(search_error)
                        logger.debug(f"search_info处理失败 - 错误类型: {error_type}, 错误信息: {error_msg}")
                        # 只在调试模式下输出完整的chunk结构
                        if logger.isEnabledFor(logging.DEBUG):
                            logger.debug(f"完整的chunk结构: {chunk}")
                            logger.debug(f"chunk.output结构: {dir(chunk.output) if hasattr(chunk, 'output') else 'No output attr'}")
                else:
                    # 如果搜索未启用，跳过search_info处理
                    logger.debug(f"模型 {model} 未启用搜索功能，跳过search_info处理")
                
                # 构建响应块，包含独立reasoning_content字段
                response_chunk = {
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": content,
                            "reasoning_content": reasoning_content
                        }
                    }]
                }
                
                yield response_chunk
                
            except (AttributeError, IndexError, KeyError, TypeError) as e:
                logger.warning(f"Failed to parse stream response chunk: {str(e)}")
                logger.debug(f"Chunk structure: {chunk}")
                continue
        
        # 如果有搜索结果，发送一个包含搜索结果的最终块
        if search_results:
            search_summary = "\n\n引用来源：\n"
            for web in search_results:
                search_summary += f"[{web.get('index', '?')}]: [{web.get('title', '')}]({web.get('url', '')})\n"
            
            yield {
                "choices": [{
                    "index": 0,
                    "delta": {
                        "content": search_summary
                    }
                }]
            }
    
    def _handle_normal_response(self, response, model: str) -> Generator[Dict[str, Any], None, None]:
        """处理非流式响应"""
        # 记录完整响应
        logger.info("\n━━━━ 完整响应 ━━━━")
        logger.info(f"Status: {response.status_code}")
        logger.info("Headers:")
        pprint(dict(response.headers))
        logger.info("Body:")
        pprint(response.output)
        
        if response.status_code != 200:
            yield {
                "error": {
                    "message": f"API错误: {response.status_code} - {response.message}",
                    "type": "api_error", 
                    "code": response.status_code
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
                
                # 合并推理内容和主要内容
                if reasoning_content:
                    full_content = f"{reasoning_content}\n\n{content}"
                else:
                    full_content = content
                
                # 添加搜索结果
                search_results = []
                if hasattr(output, 'search_info') and output.search_info:
                    try:
                        search_info = output.search_info
                        if "search_results" in search_info:
                            search_results = search_info["search_results"]
                    except:
                        pass
                
                if search_results:
                    search_summary = "\n\n引用来源：\n"
                    for web in search_results:
                        search_summary += f"[{web.get('index', '?')}]: [{web.get('title', '')}]({web.get('url', '')})\n"
                    full_content += search_summary
                
                yield {
                    "output": {
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": full_content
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
