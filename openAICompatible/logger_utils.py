import json
import logging
import time
from datetime import datetime
from typing import Any, Dict, Optional



def setup_logging():
    """设置日志配置"""
    # 创建JSON格式化器
    json_formatter = logging.Formatter(
        '%(asctime)s:\n %(message)s'
    )
    
    # 配置控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(json_formatter)
    
    # 获取根日志器并添加处理器
    root_logger = logging.getLogger()
    root_logger.addHandler(console_handler)
    root_logger.setLevel(logging.INFO)
    
    # 设置日志级别为INFO


def log_error_info(logger, error_message: str, request_path: Optional[str] = None, request_id: Optional[str] = None, extra_data: Optional[Dict[str, Any]] = None):
    """记录错误信息的友好JSON格式"""
    log_data = {
        "error": error_message,
        "endpoint": request_path,
        "request_id": request_id
    }
    
    # 合并额外的数据
    if extra_data:
        log_data.update(extra_data)
    
    logger.error("处理请求时发生错误", extra={'extra_data': log_data})




def log_raw_response_json(logger, response_data: Dict[str, Any]):
    """记录原始响应JSON的友好格式输出 - 直接输出实际返回的JSON格式"""
    # 直接使用JSON格式化输出响应数据，不做额外包装
    formatted_json = json.dumps(response_data, indent=2, ensure_ascii=False)
    logger.info(f"\n 响应JSON数据:\n{formatted_json}")





