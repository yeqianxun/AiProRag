"""
日志工具函数

提供从请求中提取用户信息和请求参数的辅助函数
"""
import json
from typing import Any, Optional, Dict
from fastapi import Request

from app.core.security import decode_access_token
from app.core.logging_config import app_logger


def extract_user_info_from_request(request: Request) -> Optional[Dict[str, Any]]:
    """
    从请求中提取用户信息（从 JWT token）

    Args:
        request: FastAPI 请求对象

    Returns:
        dict: 用户信息 { "email": "...", "is_superuser": bool } 或 None
    """
    try:
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return None

        token = auth_header.split(" ")[1].strip()
        if not token:
            return None

        payload = decode_access_token(token)
        return {
            "email": payload.get("sub", ""),
            "is_superuser": payload.get("is_superuser", False)
        }
    except Exception as e:
        app_logger.debug(f"从请求中提取用户信息失败: {e}")
        return None


def get_request_summary(request: Request) -> Dict[str, Any]:
    """
    从请求中提取摘要信息，安全处理各种请求类型

    Args:
        request: FastAPI 请求对象

    Returns:
        dict: 请求摘要数据
    """
    summary = {
        "method": request.method,
        "path": request.url.path,
        "query": dict(request.query_params),
        "client_ip": request.client.host if request.client else "unknown",
    }

    # 获取请求头摘要（仅记录关键请求头）
    headers = {}
    key_headers = ["Content-Type", "Accept", "User-Agent", "X-Request-ID"]
    for h in key_headers:
        if h in request.headers:
            headers[h] = request.headers[h]
    if headers:
        summary["headers"] = headers

    # 对于 multipart/form-data 只记录类型，不消费请求体
    content_type = request.headers.get("Content-Type", "")
    if content_type:
        summary["content_type"] = content_type

    return summary


def get_client_ip(request: Request) -> str:
    """
    获取真实客户端 IP（处理代理情况）
    """
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
