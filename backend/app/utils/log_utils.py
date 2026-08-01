"""
日志工具函数

提供从请求中提取用户信息和请求参数的辅助函数
"""
import json
from typing import Any, Optional, Dict
from fastapi import Request

from app.core.security import decode_access_token
from app.core.logging_config import app_logger


async def get_request_body(request):
    """
    从请求中提取请求体，避免重复消费请求流

    Args:
        request: FastAPI 请求对象

    Returns:
        dict: 请求体数据
    """
    try:
        content_type = request.headers.get("Content-Type", "")

        # 对于表单数据和 multipart 数据，暂不处理（避免破坏原始请求）
        if any(x in content_type.lower() for x in ["multipart/form-data", "application/x-www-form-urlencoded"]):
            return {"info": "form-data"}

        # 尝试获取 JSON 请求体
        if "application/json" in content_type.lower():
            try:
                # 先尝试从 request.state 获取，避免重复消费
                if hasattr(request.state, "body"):
                    return request.state.body

                # 读取并缓存请求体
                body = await request.body()
                if body:
                    data = json.loads(body.decode("utf-8"))
                    request.state.body = data  # 缓存以便后续使用
                    return data
            except Exception:
                pass

        return {}

    except Exception as e:
        app_logger.debug(f"获取请求体失败: {e}")
        return {}


def extract_user_info_from_request(request):
    """
    从请求中提取用户信息（从 JWT token）

    Args:
        request: FastAPI 请求对象

    Returns:
        dict: 用户信息 { "email": "...", "is_superuser": bool } 或 None
    """
    try:
        # 从 Authorization header 中获取 token
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return None

        token = auth_header.split(" ")[1].strip()
        if not token:
            return None

        # 解码 JWT token
        payload = decode_access_token(token)
        return {
            "email": payload.get("sub", ""),
            "is_superuser": payload.get("is_superuser", False)
        }

    except Exception as e:
        app_logger.debug(f"从请求中提取用户信息失败: {e}")
        return None


def format_log_data(data, max_length=1000):
    """
    格式化日志数据，避免过长

    Args:
        data: 需要格式化的数据
        max_length: 最大长度

    Returns:
        str: 格式化后的字符串
    """
    try:
        if isinstance(data, dict):
            # 过滤敏感字段
            sensitive_keys = {"password", "secret", "token", "authorization", "key", "credential"}
            filtered = {}
            for k, v in data.items():
                if k.lower() in sensitive_keys:
                    filtered[k] = "***"
                else:
                    filtered[k] = v
            data = filtered

        result = json.dumps(data, ensure_ascii=False)
        if len(result) > max_length:
            result = result[:max_length] + "..."
        return result

    except Exception:
        return str(data)
