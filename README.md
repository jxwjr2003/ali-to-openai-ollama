# 阿里云DashScope API兼容服务

基于阿里云DashScope的AI模型调用服务，提供与OpenAI和Ollama完全兼容的API接口。让开发者能够使用标准的OpenAI或Ollama API来调用阿里云DashScope的各种AI模型。

## 🚀 项目特性

### OpenAI兼容服务 (`openAICompatible/`)
- ✅ 完全兼容OpenAI REST API格式
- ✅ 支持流式和非流式响应
- ✅ 灵活的API密钥配置（请求头、请求参数、环境变量）
- ✅ 自动模型映射（gpt-3.5-turbo → qwen-turbo等）
- ✅ 健康检查接口

### Ollama兼容服务 (`ollamaCompatible/`)
- ✅ 完全兼容Ollama REST API格式
- ✅ 支持流式和非流式响应
- ✅ Bearer Token认证
- ✅ 自动模型映射
- ✅ 健康检查接口

## 📦 快速开始

### 环境要求
- Python 3.7+
- 有效的阿里云DashScope API密钥
- 网络连接（访问DashScope服务）

### 安装步骤

1. **克隆项目**
```bash
git clone <your-repo-url>
cd 阿里AI接口转换
```

2. **选择服务并安装依赖**

**OpenAI兼容服务：**
```bash
cd openAICompatible
pip install -r requirements.txt
```

**Ollama兼容服务：**
```bash
cd ollamaCompatible
pip install -r requirements.txt
```

3. **配置环境变量**

复制环境变量模板：
```bash
cp .env.example .env
```

编辑 `.env` 文件，配置您的DashScope API密钥：
```env
DASHSCOPE_API_KEY=your_dashscope_api_key_here
PORT=5000
DEBUG=False
```

4. **启动服务**

```bash
python app.py
```

服务将在 `http://localhost:5000` 启动。

## 🔧 API使用指南

### OpenAI兼容服务

**聊天补全接口** `POST /v1/chat/completions`
```bash
curl -X POST "http://localhost:5000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your_dashscope_api_key" \
  -d '{
    "model": "qwen-plus",
    "messages": [
      {"role": "user", "content": "请介绍一下人工智能"}
    ],
    "stream": false,
    "temperature": 0.7
  }'
```

**模型列表接口** `GET /v1/models`
```bash
curl "http://localhost:5000/v1/models"
```

### Ollama兼容服务

**聊天接口** `POST /api/chat`
```bash
curl -X POST "http://localhost:5000/api/chat" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your_dashscope_api_key" \
  -d '{
    "model": "qwen-plus",
    "messages": [
      {"role": "user", "content": "请介绍一下人工智能"}
    ],
    "stream": false
  }'
```

**模型列表接口** `GET /api/tags`
```bash
curl "http://localhost:5000/api/tags"
```

## 💻 代码示例

### Python客户端 - OpenAI兼容

```python
import requests
import json

BASE_URL = "http://localhost:5000"
API_KEY = "your_dashscope_api_key"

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
messages = [{"role": "user", "content": "请写一个Python Hello World程序"}]
result = chat_completion(messages)
print(result["choices"][0]["message"]["content"])
```

### Python客户端 - Ollama兼容

```python
import requests
import json

BASE_URL = "http://localhost:5000"
API_KEY = "your_dashscope_api_key"

def ollama_chat(messages, model="qwen-plus"):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    
    data = {
        "model": model,
        "messages": messages,
        "stream": False
    }
    
    response = requests.post(f"{BASE_URL}/api/chat", 
                           headers=headers, json=data)
    return response.json()

# 使用示例
messages = [{"role": "user", "content": "请解释机器学习"}]
result = ollama_chat(messages)
print(result["message"]["content"])
```

### 流式响应示例

```python
def chat_stream(messages, model="qwen-plus", service_type="openai"):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    
    if service_type == "openai":
        endpoint = "/v1/chat/completions"
        data = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": 0.7
        }
    else:  # ollama
        endpoint = "/api/chat"
        data = {
            "model": model,
            "messages": messages,
            "stream": True
        }
    
    response = requests.post(f"{BASE_URL}{endpoint}", 
                           headers=headers, json=data, stream=True)
    
    for line in response.iter_lines():
        if line:
            line = line.decode('utf-8')
            if service_type == "openai":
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
            else:  # ollama
                if line.startswith('data: '):
                    data = line[6:]
                    try:
                        chunk = json.loads(data)
                        if 'message' in chunk:
                            content = chunk['message'].get('content', '')
                            if content:
                                print(content, end='', flush=True)
                    except json.JSONDecodeError:
                        continue
```

## 🎯 模型映射

### OpenAI模型映射
| OpenAI模型      | DashScope模型 | 说明           |
| --------------- | ------------- | -------------- |
| gpt-3.5-turbo   | qwen-turbo    | 通用模型       |
| gpt-4           | qwen-plus     | 增强模型       |
| gpt-4-turbo     | qwen-max      | 最强模型       |
| claude-3-opus   | qwen-max      | 映射到最强模型 |
| claude-3-sonnet | qwen-plus     | 映射到增强模型 |

### Ollama模型映射
| Ollama模型     | DashScope模型  | 说明          |
| -------------- | -------------- | ------------- |
| qwen-turbo     | qwen-turbo     | 通用模型      |
| qwen-plus      | qwen-plus      | 增强模型      |
| qwen-max       | qwen-max       | 最强模型      |
| llama2-7b-chat | llama2-7b-chat | Llama2 7B模型 |

### 支持的DashScope原生模型
- qwen-turbo, qwen-plus, qwen-max
- qwen-7b-chat, qwen-14b-chat, qwen-72b-chat
- llama2-7b-chat, llama2-13b-chat, llama2-70b-chat
- qwen3-coder-plus, qwen3-coder-flash
- deepseek-v3.2-exp, deepseek-r1-0528
- glm-4.6, Moonshot-Kimi-K2-Instruct
- qwen-deep-research, abab6.5s-chat

## 🚢 部署指南

### 开发环境
```bash
python app.py
```

### 生产环境（使用gunicorn）
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Docker部署
创建 `Dockerfile`：
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 5000
CMD ["python", "app.py"]
```

构建并运行：
```bash
docker build -t dashscope-api .
docker run -p 5000:5000 -e DASHSCOPE_API_KEY=your_key dashscope-api
```

## 🔍 故障排除

### 常见问题

1. **API密钥无效**
   - 检查DashScope控制台获取有效API密钥
   - 确认服务已开通并有足够余额

2. **认证失败（401错误）**
   - 确认请求头包含正确的Authorization头
   - 格式：`Authorization: Bearer your_api_key`
   - 检查API密钥是否过期

3. **模型不支持**
   - 查看支持的模型列表
   - 确认模型名称拼写正确

4. **服务无法启动**
   - 检查端口5000是否被占用
   - 确认Python版本为3.7+
   - 验证依赖包安装完整

5. **网络连接问题**
   - 确认可以访问DashScope服务
   - 检查防火墙和网络设置

### 日志调试
设置 `DEBUG=true` 环境变量开启详细日志：
```bash
export DEBUG=true
python app.py
```

## 📋 服务对比

| 特性     | OpenAI兼容服务                 | Ollama兼容服务  |
| -------- | ------------------------------ | --------------- |
| API标准  | OpenAI REST API                | Ollama REST API |
| 主要端点 | `/v1/chat/completions`         | `/api/chat`     |
| 认证方式 | 多种（请求头、参数、环境变量） | Bearer Token    |
| 适用场景 | 迁移OpenAI应用                 | 迁移Ollama应用  |
| 流式响应 | ✅                              | ✅               |
| 模型列表 | `/v1/models`                   | `/api/tags`     |

## 🤝 贡献指南

欢迎贡献代码！请遵循以下步骤：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 📞 支持

如果您遇到问题：
1. 查看本文档的故障排除部分
2. 检查项目的 [Issues](https://github.com/your-repo/issues) 页面
3. 创建新的Issue并提供详细描述

## 🔗 相关链接

- [阿里云DashScope文档](https://help.aliyun.com/zh/dashscope/)
- [OpenAI API文档](https://platform.openai.com/docs/api-reference)
- [Ollama API文档](https://github.com/ollama/ollama/blob/main/docs/api.md)

---

**注意**: 使用本服务前，请确保您已阅读并同意阿里云DashScope的服务条款。
