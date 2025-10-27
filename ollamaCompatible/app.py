from flask import Flask, request, jsonify, Response, stream_with_context
import logging
import os
import json
import uuid
from datetime import datetime
from config import Config
from ollama_adapter import OllamaAdapter
from dashscope_service import DashScopeService

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# 全局服务实例
dashscope_service = None

def initialize_service(api_key: str):
    """初始化DashScope服务"""
    global dashscope_service
    if not dashscope_service or dashscope_service.api_key != api_key:
        dashscope_service = DashScopeService(api_key)

@app.route('/api/chat', methods=['POST'])
def chat_completion():
    """聊天补全接口 - 兼容Ollama格式"""
    try:
        # 生成唯一请求ID
        request_id = str(uuid.uuid4())[:8]
        
        # 获取请求数据
        request_data = request.get_json()
        if not request_data:
            return jsonify(OllamaAdapter.create_error_response("请求体必须是JSON格式")), 400
        
        # 记录原始请求 (过滤敏感信息)
        safe_request_data = request_data.copy()
        safe_request_data.pop('api_key', None)
        logger.debug(f"[{request_id}] 原始请求: {json.dumps(safe_request_data, ensure_ascii=False)}")
        
        # 从请求头获取API密钥
        auth_header = request.headers.get('Authorization')
        if not auth_header or not auth_header.startswith('Bearer '):
            logger.error(f"[{request_id}] 认证头缺失或格式错误: {auth_header}")
            return jsonify(OllamaAdapter.create_error_response("认证头缺失或格式错误")), 401
        
        api_key = auth_header.split(' ')[1]
        if not api_key:
            logger.error(f"[{request_id}] 认证头中缺少API密钥")
            return jsonify(OllamaAdapter.create_error_response("认证头中缺少API密钥")), 401
        
        # 验证API密钥
        if not Config.validate_api_key(api_key):
            logger.error(f"[{request_id}] 无效的API密钥: {api_key}")
            return jsonify(OllamaAdapter.create_error_response("无效的API密钥")), 401
        
        # 初始化服务
        initialize_service(api_key)
        
        # 转换请求格式
        dashscope_request = OllamaAdapter.convert_to_dashscope_format(request_data)
        
        # 记录转换后请求
        logger.debug(f"[{request_id}] 转换后请求: {json.dumps(dashscope_request, ensure_ascii=False)}")
        
        # 获取流式参数
        stream = request_data.get("stream", False)
        model = request_data.get("model", Config.DEFAULT_MODEL)
        
        if stream:
            # 流式响应
            def generate_stream():
                try:
                    # 打印流式传输开始标记
                    print(f"\n━━━━ 流式响应开始 (请求ID: {request_id}) ━━━━", flush=True)
                    
                    # 传递请求ID
                    firstThink = False
                    firstContent = False
                    for chunk in dashscope_service.chat_completion(**dashscope_request, request_id=request_id):
                        if 'error' in chunk:
                            error_msg = chunk['error']['message']
                            logger.error(f"AI回复错误: {error_msg}")
                            print(f"\n❌ 错误: {error_msg}", flush=True)
                            yield f"{json.dumps(OllamaAdapter.create_error_response(error_msg))}\n"
                            return
                        
                        # 正确处理嵌套结构
                        try:
                            choices = chunk.get('choices', [])
                            if choices and 'delta' in choices[0]:
                                delta = choices[0]['delta']
                                content = delta.get('content', '')
                                thinking = delta.get('reasoning_content', '')
                                
                                # 严格分离thinking和content处理
                                # 处理thinking内容（深度思考）
                                if thinking:
                                    if not firstThink:
                                        print("\n\n🤔 深度思考:\n", flush=True)
                                        firstThink = True
                                    print(thinking, end='', flush=True)
                                    ollama_chunk = OllamaAdapter.convert_to_ollama_format(
                                        chunk, 
                                        model, 
                                        content_type="thinking"
                                    )
                                    yield f"{json.dumps(ollama_chunk)}\n"
                                
                                # 处理content内容（正常回答）
                                if content:
                                    if not firstContent:
                                        print("\n\n💬 AI回答:\n", flush=True)
                                        firstContent = True
                                    print(content, end='', flush=True)
                                    ollama_chunk = OllamaAdapter.convert_to_ollama_format(
                                        chunk, 
                                        model, 
                                        content_type="content"
                                    )
                                    yield f"{json.dumps(ollama_chunk)}\n"
                        except Exception as e:
                            logger.error(f"流式块处理失败: {str(e)}")
                            yield f"{json.dumps(OllamaAdapter.create_error_response(f'流式块处理失败: {str(e)}'))}\n"
                    
                    # 发送结束标志
                    end_response = OllamaAdapter.convert_to_ollama_format(
                        {},  # 空响应，因为这是结束标志
                        model,
                        is_final_chunk=True,
                        metrics={
                            "total_duration": 53030677834,
                            "load_duration": 5914996792,
                            "prompt_eval_count": 16,
                            "prompt_eval_duration": 359074084,
                            "eval_count": 1615,
                            "eval_duration": 46510024112
                        }
                    )
                    yield f"{json.dumps(end_response)}\n"
                    
                    # 打印流式传输完成标记
                    print(f"\n━━━━ 流式响应完成 ━━━━", flush=True)
                    print("\n✅ 回答完成", flush=True)
                    
                except Exception as e:
                    logger.error(f"流式响应生成失败: {str(e)}")
                    print(f"\n❌ 流式响应错误: {str(e)}", flush=True)
                    yield f"{json.dumps(OllamaAdapter.create_error_response(f'流式响应生成失败: {str(e)}'))}\n"
            
            return Response(
                stream_with_context(generate_stream()),
                mimetype='text/event-stream',
                headers={
                    'Cache-Control': 'no-cache',
                    'Connection': 'keep-alive',
                }
            )
        else:
            # 非流式响应
            response_chunks = []
            # 传递请求ID
            for chunk in dashscope_service.chat_completion(**dashscope_request, request_id=request_id):
                if 'error' in chunk:
                    return jsonify(OllamaAdapter.create_error_response(chunk['error']['message'])), 500
                response_chunks.append(chunk)
            
            # 合并响应块
            if response_chunks:
                final_response = response_chunks[-1]
                ollama_response = OllamaAdapter.convert_to_ollama_format(
                    final_response, 
                    model,
                    is_final_chunk=True
                )
                # 记录最终响应
                logger.debug(f"[{request_id}] 最终响应: {json.dumps(ollama_response, ensure_ascii=False)}")
                
                # 展示深度思考和AI回答
                reasoning_content = ollama_response.get('message', {}).get('reasoning_content', '')
                content = ollama_response.get('message', {}).get('content', '')
                
                if reasoning_content:
                    print(f"\n🤔 深度思考: {reasoning_content}")
                
                if content:
                    print(f"\n💬 AI回答: {content}")
                
                print("\n✅ 回答完成")
                
                return jsonify(ollama_response)
            else:
                error_response = OllamaAdapter.create_error_response("未收到有效响应")
                # 记录错误响应
                logger.error(f"[{request_id}] 响应错误: {json.dumps(error_response)}")
                return jsonify(error_response), 500
                
    except Exception as e:
        logger.error(f"Chat completions error: {str(e)}")
        return jsonify(OllamaAdapter.create_error_response(f"服务器内部错误: {str(e)}")), 500


@app.route('/api/tags', methods=['GET'])
def list_models():
    """获取模型列表接口 - 兼容Ollama格式"""
    try:
        models_response = OllamaAdapter.create_ollama_tags_response()
        return jsonify(models_response)
    except Exception as e:
        logger.error(f"获取模型列表失败: {str(e)}")
        error_response = OllamaAdapter.create_error_response(f"获取模型列表失败: {str(e)}")
        return jsonify(error_response), 500

@app.route('/v1/models', methods=['GET'])
def v1_models():
    """获取模型列表接口 - 兼容Ollama官方格式"""
    try:
        models_response = OllamaAdapter.create_models_response()
        return jsonify({
            "object": "list",
            "data": models_response["models"]
        })
    except Exception as e:
        logger.error(f"获取模型列表失败: {str(e)}")
        error_response = OllamaAdapter.create_error_response(f"获取模型列表失败: {str(e)}")
        return jsonify(error_response), 500

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        "status": "healthy",
        "service": "dashscope-ollama-adapter",
        "timestamp": int(uuid.uuid1().time)
    })

@app.route('/')
def index():
    """首页"""
    return jsonify({
        "message": "DashScope Ollama兼容API服务",
        "version": "1.0.0",
            "endpoints": {
                "chat": "/api/chat",
                "models (Ollama兼容)": "/api/tags",
                "models (官方格式)": "/v1/models",
                "health": "/health"
            }
    })

@app.errorhandler(404)
def handle_404(error):
    """处理404错误"""
    logger.error(f"\n=== 404请求详情 ===\n"
                f"方法: {request.method}\n"
                f"路径: {request.path}\n"
                f"头部: {dict(request.headers)}\n"
                f"正文: {request.get_data(as_text=True)}\n"
                "=====================")
    return jsonify(OllamaAdapter.create_error_response("路径不存在")), 404

if __name__ == '__main__':
    # 启动服务
    port = int(os.getenv('PORT', 11434))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    
    logger.info(f"Starting DashScope Ollama兼容API服务 on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)
