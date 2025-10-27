from flask import Flask, request, jsonify, Response, stream_with_context
import logging
import os
import json
import uuid
from config import Config
from openai_adapter import OpenAIAdapter
from dashscope_service import DashScopeService
from logger_utils import setup_logging, log_raw_response_json, log_error_info

# 配置日志
setup_logging()
logger = logging.getLogger(__name__)

app = Flask(__name__)

# 全局服务实例
dashscope_service = None

def get_api_key_from_request() -> str:
    """从请求中获取API密钥"""
    # 优先从Authorization头获取
    auth_header = request.headers.get('Authorization', '')
    if auth_header.startswith('Bearer '):
        return auth_header[7:]
    
    # 从请求参数获取
    api_key = request.json.get('api_key', '') if request.json else ''
    if not api_key:
        # 从环境变量获取默认密钥
        api_key = Config.DEFAULT_API_KEY
    
    return api_key

def initialize_service(api_key: str):
    """初始化DashScope服务"""
    global dashscope_service
    if not dashscope_service or dashscope_service.api_key != api_key:
        dashscope_service = DashScopeService(api_key)

@app.route('/v1/chat/completions', methods=['POST'])
@app.route('/v1/chat/completion', methods=['POST'])
@app.route('/chat/completions', methods=['POST'])
def chat_completions():
    """聊天补全接口 - 兼容OpenAI格式"""
    try:
        # 获取请求数据
        request_data = request.get_json()
        if not request_data:
            return jsonify(OpenAIAdapter.create_error_response("请求体必须是JSON格式")), 400
        
        # 提取用户消息用于日志记录
        user_messages = [msg for msg in request_data.get('messages', []) if msg.get('role') == 'user']
        last_user_message = user_messages[-1].get('content', '') if user_messages else ''
        
        # 生成请求ID
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        
        
        # 获取API密钥
        api_key = get_api_key_from_request()
        if not api_key:
            return jsonify(OpenAIAdapter.create_error_response("未提供API密钥")), 401
        
        # 验证API密钥
        if not Config.validate_api_key(api_key):
            return jsonify(OpenAIAdapter.create_error_response("无效的API密钥")), 401
        
        # 初始化服务
        initialize_service(api_key)
        
        # 转换请求格式
        dashscope_request = OpenAIAdapter.convert_to_dashscope_format(request_data)
        
        # 获取流式参数
        stream = request_data.get('stream', False)
        model = request_data.get('model', Config.DEFAULT_MODEL)
        
        if stream:
            # 流式响应
            def generate_stream():
                try:
                    for chunk in dashscope_service.chat_completion(**dashscope_request):
                        if 'error' in chunk:
                            error_msg = chunk['error']['message']
                            log_error_info(logger, f"AI回复错误: {error_msg}", request.path, request_id)
                            yield f"data: {json.dumps(OpenAIAdapter.create_error_response(error_msg, request_id))}\n\n"
                            return
                        
                        # 转换为OpenAI格式
                        openai_chunk = OpenAIAdapter.convert_to_openai_format(
                            chunk, request_id, model
                        )
                        
                        
                        # 流式展示深度思考和AI回答
                        if 'choices' in openai_chunk and openai_chunk['choices']:
                            delta = openai_chunk['choices'][0].get('delta', {})
                            reasoning_content = delta.get('reasoning_content', '')
                            content = delta.get('content', '')
                            
                        # 跟踪当前输出状态
                        if not hasattr(generate_stream, 'current_section'):
                            generate_stream.current_section = None
                        
                        # 处理深度思考内容
                        if reasoning_content:
                            if generate_stream.current_section != 'reasoning':
                                # 如果是新的思考段落，记录标题
                                print("\n\n🤔 深度思考:\n")
                                generate_stream.current_section = 'reasoning'
                            # 记录深度思考内容
                            print(reasoning_content, end='', flush=True)
                        
                        # 处理AI回答内容
                        if content:
                            if generate_stream.current_section != 'response':
                                # 如果是新的回答段落，记录标题
                                print("\n\n💬 AI回答:\n")
                                generate_stream.current_section = 'response'
                            # 记录AI回答内
                            print(content, end='', flush=True)
                        
                        yield f"data: {json.dumps(openai_chunk)}\n\n"
                    
                    # 流式展示完成
                    # log_stream_content(logger, "completion", "✅ 回答完成", request_id)
                    print("\n\n✅ 回答完成\n")
                    
                    # 发送结束标记
                    yield "data: [DONE]\n\n"
                    
                except Exception as e:
                    log_error_info(logger, f"流式响应生成失败: {str(e)}", request.path, request_id)
                    yield f"data: {json.dumps(OpenAIAdapter.create_error_response(f'流式响应生成失败: {str(e)}', request_id))}\n\n"
            
            return Response(
                stream_with_context(generate_stream()),
                mimetype='text/plain',
                headers={
                    'Cache-Control': 'no-cache',
                    'Connection': 'keep-alive',
                }
            )
        else:
            # 非流式响应
            response_chunks = []
            for chunk in dashscope_service.chat_completion(**dashscope_request):
                if 'error' in chunk:
                    return jsonify(OpenAIAdapter.create_error_response(chunk['error']['message'], request_id)), 500
                response_chunks.append(chunk)
            
            # 合并响应块
            if response_chunks:
                final_response = response_chunks[-1]
                openai_response = OpenAIAdapter.convert_to_openai_format(
                    final_response, request_id, model
                )
                
                # 提取AI回复内容用于展示
                ai_response_content = ""
                reasoning_content = ""
                if 'choices' in openai_response and openai_response['choices']:
                    message = openai_response['choices'][0].get('message', {})
                    ai_response_content = message.get('content', '')
                    reasoning_content = openai_response.get('reasoning_content', '')
                
                # 展示深度思考和AI回答
                if reasoning_content:
                    print("\n\n🤔 深度思考:\n")
                    print(reasoning_content)

                
                if ai_response_content:
                    print("\n\n💬 AI回答:\n")
                    print(ai_response_content)

                
                print("\n\n✅ 回答完成\n")
                
                return jsonify(openai_response)
            else:
                error_response = OpenAIAdapter.create_error_response("未收到有效响应", request_id)
                log_error_info(logger, "未收到有效响应", request.path, request_id)
                return jsonify(error_response), 500
                
    except Exception as e:
        log_error_info(logger, f"Chat completions error: {str(e)}", request.path)
        return jsonify(OpenAIAdapter.create_error_response(f"服务器内部错误: {str(e)}")), 500

@app.route('/v1/model', methods=['GET'])
@app.route('/v1/models', methods=['GET'])
@app.route('/models', methods=['GET'])
def list_models():
    """获取模型列表接口 - 兼容OpenAI格式"""
    try:
        models_response = OpenAIAdapter.create_models_response()
        # 记录用户体验展示的模型列表JSON数据
        log_raw_response_json(logger, models_response)
        return jsonify(models_response)
    except Exception as e:
        error_response = OpenAIAdapter.create_error_response(f"获取模型列表失败: {str(e)}")
        log_error_info(logger, str(e), request.path)
        return jsonify(error_response), 500

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        "status": "healthy",
        "service": "dashscope-openai-adapter",
        "timestamp": int(uuid.uuid1().time)
    })

@app.route('/')
def index():
    """首页"""
    return jsonify({
        "message": "DashScope OpenAI兼容API服务",
        "version": "1.0.0",
        "endpoints": {
            "chat": "/v1/chat/completions",
            "models": "/v1/models",
            "health": "/health"
        }
    })

@app.errorhandler(404)
def handle_404(error):
    """处理404错误"""
    log_data = {
        "method": request.method,
        "path": request.path,
        "headers": dict(request.headers),
        "body": request.get_data(as_text=True)
    }
    log_error_info(logger, "路径不存在", request.path, extra_data=log_data)
    return jsonify(OpenAIAdapter.create_error_response("路径不存在")), 404

if __name__ == '__main__':
    # 启动服务
    port = int(os.getenv('PORT', 8000))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    
    logger.info(f"Starting DashScope OpenAI兼容API服务 on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)
