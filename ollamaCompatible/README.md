# DashScope Ollama兼容API服务

基于阿里云DashScope的AI模型调用服务，提供与Ollama兼容的API接口。

## 功能特性

- ✅ 完全兼容Ollama API格式
- ✅ 支持流式和非流式响应
- ✅ 支持多种DashScope模型
- ✅ 灵活的API密钥配置
- ✅ 模型自动映射
- ✅ 健康检查接口

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 认证配置

服务使用Bearer Token认证，通过请求头传递API密钥：

```bash
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your_dashscope_api_key_here" \
  -d '{
    "model": "qwen-plus",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

### 3. 启动服务

```bash
python app.py
```

服务将在 `http://localhost:5000` 启动。

## API接口

### 聊天补全接口

**Endpoint:** `POST /api/chat`

**请求格式 (兼容Ollama):**
```json
{
  "model": "qwen-plus",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Hello!"}
  ],
  "stream": false,
  "options": {
    "temperature": 0.7
  }
}
```

**响应格式 (兼容Ollama):**
```json
{
  "model": "qwen-plus",
  "created_at": "2023-08-04T19:22:45.499Z",
  "message": {
    "role": "assistant",
    "content": "Hello there!"
  },
  "done": true
}
```

### 模型列表接口

**Endpoint:** `GET /api/tags`

返回支持的模型列表。

### 生成接口

**Endpoint:** `POST /api/generate`

用于简单的文本生成任务。

### 健康检查接口

**Endpoint:** `GET /health`

检查服务状态。

## API密钥配置

服务使用Bearer Token认证，通过Authorization请求头传递API密钥：

```
Authorization: Bearer your_dashscope_api_key_here
```

## 支持的模型

| Ollama模型名    | DashScope模型   | 说明           |
| --------------- | --------------- | -------------- |
| qwen-turbo      | qwen-turbo      | 通用模型       |
| qwen-plus       | qwen-plus       | 增强模型       |
| qwen-max        | qwen-max        | 最强模型       |
| llama2-7b-chat  | llama2-7b-chat  | Llama2 7B模型  |
| llama2-13b-chat | llama2-13b-chat | Llama2 13B模型 |

### 原生DashScope模型
- qwen-turbo
- qwen-plus
- qwen-max
| qwen3-coder-plus |
| qwen3-coder-flash |
| deepseek-v3.2-exp |
| deepseek-r1-0528 |
| glm-4.6 |
| Moonshot-Kimi-K2-Instruct |
| qwen-deep-research |
| abab6.5s-chat |
| llama2-7b-chat |
| llama2-13b-chat |
| llama2-70b-chat

## 使用示例

### Python客户端示例

```python
import requests
import json

# 配置
BASE_URL = "http://localhost:5000"
API_KEY = "your_dashscope_api_key_here"  # 替换为有效密钥

# 聊天请求
def chat_completion(messages, model="qwen-plus"):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    
    data = {
        "model": model,
        "messages": messages,
        "stream": False
    }
    
    response = requests.post(f"{BASE_URL}/api/chat", json=data, headers=headers)
    return response.json()

# 使用示例
messages = [
    {"role": "user", "content": "请介绍一下人工智能"}
]
result = chat_completion(messages)
print(result["message"]["content"])
```

### 流式请求示例

```python
def chat_completion_stream(messages, model="qwen-plus"):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    
    data = {
        "model": model,
        "messages": messages,
        "stream": True
    }
    
    response = requests.post(f"{BASE_URL}/api/chat", json=data, headers=headers, stream=True)
    
    for line in response.iter_lines():
        if line:
            line = line.decode('utf-8')
            if line.startswith('data: '):
                data = line[6:]
                if data == '[DONE]':
                    break
                try:
                    chunk = json.loads(data)
                    if 'message' in chunk:
                        content = chunk['message'].get('content', '')
                        if content:
                            print(content, end='', flush=True)
```

## 部署说明

### 开发环境
```bash
python app.py
```

### 生产环境
建议使用WSGI服务器部署：

```bash
# 使用gunicorn
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Docker部署
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 5000
CMD ["python", "app.py"]
```

## 故障排除

### 常见问题

1. **API密钥无效**
   - 检查API密钥是否正确
   - 确认DashScope服务已开通

2. **认证失败 (401错误)**
   - 确认请求头包含正确的Authorization头
   - 格式应为: `Authorization: Bearer your_api_key`

3. **模型不支持**
   - 检查模型名称是否正确
   - 查看支持的模型列表

4. **服务无法启动**
   - 检查端口是否被占用
   - 确认依赖包已安装

### 日志查看
服务日志会输出到控制台，可以通过设置 `DEBUG=true` 环境变量开启详细日志。

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request来改进这个项目。
