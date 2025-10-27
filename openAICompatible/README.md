# DashScope OpenAI兼容API服务

基于阿里云DashScope的AI模型调用服务，提供与OpenAI兼容的API接口。

## 功能特性

- ✅ 完全兼容OpenAI API格式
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

### 2. 配置环境变量

复制环境变量模板文件：

```bash
cp .env.example .env
```

编辑 `.env` 文件，配置您的DashScope API密钥：

```env
DASHSCOPE_API_KEY=your_dashscope_api_key_here
PORT=5000
DEBUG=False
```

### 3. 启动服务

```bash
python app.py
```

服务将在 `http://localhost:5000` 启动。

## API接口

### 聊天补全接口

**Endpoint:** `POST /v1/chat/completions`

**请求格式 (兼容OpenAI):**
```json
{
  "model": "qwen-plus",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Hello!"}
  ],
  "stream": false,
  "temperature": 0.7
}
```

**响应格式 (兼容OpenAI):**
```json
{
  "id": "chatcmpl-123",
  "object": "chat.completion",
  "created": 1677652288,
  "model": "qwen-plus",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Hello there!"
    },
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 9,
    "completion_tokens": 12,
    "total_tokens": 21
  }
}
```

### 模型列表接口

**Endpoint:** `GET /v1/models`

返回支持的模型列表。

### 健康检查接口

**Endpoint:** `GET /health`

检查服务状态。

## API密钥配置

支持多种方式配置API密钥：

### 1. 请求头认证 (推荐)
```bash
curl -X POST "http://localhost:5000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your_dashscope_api_key" \
  -d '{
    "model": "qwen-plus",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### 2. 请求参数
```json
{
  "api_key": "your_dashscope_api_key",
  "model": "qwen-plus",
  "messages": [{"role": "user", "content": "Hello!"}]
}
```

### 3. 环境变量
在 `.env` 文件中设置 `DASHSCOPE_API_KEY`

## 支持的模型

| OpenAI模型名    | DashScope模型 | 说明           |
| --------------- | ------------- | -------------- |
| gpt-3.5-turbo   | qwen-turbo    | 通用模型       |
| gpt-4           | qwen-plus     | 增强模型       |
| gpt-4-turbo     | qwen-max      | 最强模型       |
| claude-3-opus   | qwen-max      | 映射到最强模型 |
| claude-3-sonnet | qwen-plus     | 映射到增强模型 |

### 原生DashScope模型
- qwen-turbo
- qwen-plus
- qwen-max
- qwen-7b-chat
- qwen-14b-chat
- qwen-72b-chat
- llama2-7b-chat
- llama2-13b-chat
- llama2-70b-chat

## 使用示例

### Python客户端示例

```python
import requests
import json

# 配置
BASE_URL = "http://localhost:5000"
API_KEY = "your_dashscope_api_key"

# 非流式请求
def chat_completion(messages, model="qwen-plus"):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    
    data = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": 0.7
    }
    
    response = requests.post(f"{BASE_URL}/v1/chat/completions", 
                           headers=headers, json=data)
    return response.json()

# 使用示例
messages = [
    {"role": "user", "content": "请介绍一下人工智能"}
]
result = chat_completion(messages)
print(result["choices"][0]["message"]["content"])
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
        "stream": True,
        "temperature": 0.7
    }
    
    response = requests.post(f"{BASE_URL}/v1/chat/completions", 
                           headers=headers, json=data, stream=True)
    
    for line in response.iter_lines():
        if line:
            line = line.decode('utf-8')
            if line.startswith('data: '):
                data = line[6:]
                if data == '[DONE]':
                    break
                try:
                    chunk = json.loads(data)
                    if 'choices' in chunk and chunk['choices']:
                        content = chunk['choices'][0].get('delta', {}).get('content', '')
                        if content:
                            print(content, end='', flush=True)
                except json.JSONDecodeError:
                    continue

# 使用示例
messages = [
    {"role": "user", "content": "请写一个关于Python的简短介绍"}
]
chat_completion_stream(messages)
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

2. **模型不支持**
   - 检查模型名称是否正确
   - 查看支持的模型列表

3. **服务无法启动**
   - 检查端口是否被占用
   - 确认依赖包已安装

### 日志查看
服务日志会输出到控制台，可以通过设置 `DEBUG=true` 环境变量开启详细日志。

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request来改进这个项目。
