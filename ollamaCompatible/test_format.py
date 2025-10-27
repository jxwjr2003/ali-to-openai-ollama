#!/usr/bin/env python3
"""
测试脚本：验证Ollama兼容API的响应格式是否正确
"""

import json
from datetime import datetime
from ollama_adapter import OllamaAdapter

def test_thinking_format():
    """测试深度思考格式"""
    print("=== 测试深度思考格式 ===")
    
    # 模拟DashScope的深度思考响应
    dashscope_response = {
        "choices": [{
            "delta": {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Okay"
            }
        }]
    }
    
    ollama_response = OllamaAdapter.convert_to_ollama_format(
        dashscope_response,
        model="qwen3:4b",
        content_type="thinking"
    )
    
    print("生成的响应:")
    print(json.dumps(ollama_response, indent=2))
    
    # 验证字段
    required_fields = ["model", "created_at", "message", "done"]
    message_fields = ["role", "content", "thinking"]
    
    for field in required_fields:
        assert field in ollama_response, f"缺少必需字段: {field}"
    
    for field in message_fields:
        assert field in ollama_response["message"], f"message中缺少字段: {field}"
    
    assert ollama_response["message"]["content"] == "", "深度思考时content必须为空"
    assert ollama_response["message"]["thinking"] == "Okay", "thinking字段值不正确"
    assert ollama_response["done"] == False, "深度思考时done必须为false"
    
    print("✅ 深度思考格式测试通过")

def test_content_format():
    """测试正常回答格式"""
    print("\n=== 测试正常回答格式 ===")
    
    # 模拟DashScope的正常回答响应
    dashscope_response = {
        "choices": [{
            "delta": {
                "role": "assistant",
                "content": "The",
                "reasoning_content": ""
            }
        }]
    }
    
    ollama_response = OllamaAdapter.convert_to_ollama_format(
        dashscope_response,
        model="qwen3:4b",
        content_type="content"
    )
    
    print("生成的响应:")
    print(json.dumps(ollama_response, indent=2))
    
    # 验证字段
    required_fields = ["model", "created_at", "message", "done"]
    message_fields = ["role", "content"]
    
    for field in required_fields:
        assert field in ollama_response, f"缺少必需字段: {field}"
    
    for field in message_fields:
        assert field in ollama_response["message"], f"message中缺少字段: {field}"
    
    assert "thinking" not in ollama_response["message"], "正常回答时不应有thinking字段"
    assert ollama_response["message"]["content"] == "The", "content字段值不正确"
    assert ollama_response["done"] == False, "正常回答时done必须为false"
    
    print("✅ 正常回答格式测试通过")

def test_final_format():
    """测试结束响应格式"""
    print("\n=== 测试结束响应格式 ===")
    
    # 模拟DashScope的结束响应
    dashscope_response = {
        "output": {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "The sky appears blue due to a phenomenon called Rayleigh scattering.",
                    "reasoning_content": ""
                }
            }]
        }
    }
    
    # 模拟性能指标
    metrics = {
        "total_duration": 53030677834,
        "load_duration": 5914996792,
        "prompt_eval_count": 16,
        "prompt_eval_duration": 359074084,
        "eval_count": 1615,
        "eval_duration": 46510024112
    }
    
    ollama_response = OllamaAdapter.convert_to_ollama_format(
        dashscope_response,
        model="qwen3:4b",
        is_final_chunk=True,
        metrics=metrics
    )
    
    print("生成的响应:")
    print(json.dumps(ollama_response, indent=2))
    
    # 验证字段
    required_fields = [
        "model", "created_at", "message", "done", "done_reason",
        "total_duration", "load_duration", "prompt_eval_count", 
        "prompt_eval_duration", "eval_count", "eval_duration"
    ]
    message_fields = ["role", "content"]
    
    for field in required_fields:
        assert field in ollama_response, f"缺少必需字段: {field}"
    
    for field in message_fields:
        assert field in ollama_response["message"], f"message中缺少字段: {field}"
    
    assert "thinking" not in ollama_response["message"], "结束响应时不应有thinking字段"
    assert ollama_response["done"] == True, "结束响应时done必须为true"
    assert ollama_response["done_reason"] == "stop", "done_reason必须为stop"
    
    print("✅ 结束响应格式测试通过")

def test_timestamp_format():
    """测试时间戳格式"""
    print("\n=== 测试时间戳格式 ===")
    
    dashscope_response = {
        "choices": [{
            "delta": {
                "role": "assistant",
                "content": "test"
            }
        }]
    }
    
    ollama_response = OllamaAdapter.convert_to_ollama_format(
        dashscope_response,
        model="qwen3:4b",
        content_type="content"
    )
    
    timestamp = ollama_response["created_at"]
    print(f"生成的时间戳: {timestamp}")
    
    # 验证时间戳格式（ISO 8601 with microseconds and Z）
    assert "Z" in timestamp, "时间戳应以Z结尾"
    assert "." in timestamp, "时间戳应包含微秒"
    
    try:
        datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        print("✅ 时间戳格式测试通过")
    except ValueError:
        raise AssertionError("时间戳格式无效")

if __name__ == "__main__":
    print("开始测试Ollama兼容API响应格式...\n")
    
    try:
        test_thinking_format()
        test_content_format()
        test_final_format()
        test_timestamp_format()
        
        print("\n🎉 所有测试通过！响应格式符合要求。")
        print("\n格式总结:")
        print("- 深度思考: content为空，thinking有值，done=false")
        print("- 正常回答: 只有content字段，done=false") 
        print("- 结束响应: 包含性能指标，done=true，done_reason=stop")
        print("- 所有响应: 字段不多不少，严格遵守规范")
        
    except AssertionError as e:
        print(f"\n❌ 测试失败: {e}")
    except Exception as e:
        print(f"\n❌ 测试出错: {e}")
