"""
访问日志中间件

记录每个 HTTP 请求的详细信息，包括：
- 请求方法、路径、查询参数
- 响应状态码
- 处理耗时
- 客户端 IP
- 请求头信息
- 请求体内容
- 用户信息（从 JWT token 提取）
"""
import re
import time
import json
from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from app.core.logging_config import access_logger
from app.utils.log_utils import extract_user_info_from_request, format_log_data


# 默认不需要记录访问日志的路径模式
DEFAULT_SKIP_PATTERNS = [
    r"^/health$",
    r"^/docs",
    r"^/redoc",
    r"^/openapi.json",
    r"^/metrics$",
]

# 需要记录的关键请求头
KEY_HEADERS = [
    "User-Agent",
    "Content-Type",
    "Accept",
    "X-Request-ID",
]


class AccessLogMiddleware(BaseHTTPMiddleware):
    """HTTP 访问日志中间件"""

    def __init__(
        self,
        app,
        skip_patterns=None,
    ):
        super().__init__(app)
        self._skip_patterns = [
            re.compile(p) for p in (skip_patterns or DEFAULT_SKIP_PATTERNS)
        ]

    def _should_skip(self, path):
        """判断指定路径是否需要跳过日志记录"""
        return any(pattern.search(path) for pattern in self._skip_patterns)

    async def dispatch(
        self,
        request,
        call_next,
    ):
        # 跳过不需要记录的路径
        if self._should_skip(request.url.path):
            return await call_next(request)

        start_time = time.perf_counter()

        # 获取客户端 IP
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            client_ip = forwarded.split(",")[0].strip()
        else:
            client_ip = request.client.host if request.client else "unknown"

        # 获取关键请求头信息
        headers_info = {}
        for header in KEY_HEADERS:
            if header in request.headers:
                value = request.headers[header]
                headers_info[header] = value

        # 获取查询参数
        query_params = dict(request.query_params)

        # 提取用户信息
        user_info = extract_user_info_from_request(request)

        # 获取请求体内容类型
        content_type = request.headers.get("Content-Type", "")

        # 用于存储请求体的变量
        request_body = {}
        body_bytes = b""

        # 包装 receive 方法以安全获取请求体
        receive_original = request._receive

        async def receive_with_log():
            nonlocal body_bytes
            message = await receive_original()
            if message.get("type") == "http.request":
                body_bytes += message.get("body", b"")
                if not message.get("more_body", False):
                    # 完整请求体已接收，尝试解析
                    try:
                        if body_bytes and content_type and "application/json" in content_type.lower():
                            content_len = len(body_bytes)
                            if content_len < 1024 * 100:  # 限制大小
                                request_body.update(json.loads(body_bytes.decode("utf-8")))
                    except Exception:
                        pass
            return message

        request._receive = receive_with_log

        # 调用下一个中间件/路由
        response = await call_next(request)

        # 计算处理耗时
        process_time = time.perf_counter() - start_time

        # 收集所有日志数据
        log_data = {
            "method": request.method,
            "path": request.url.path,
            "query_params": query_params,
            "status_code": response.status_code,
            "process_time": f"{process_time:.4f}s",
            "client_ip": client_ip,
            "headers": headers_info,
            "request_body": request_body,
        }

        # 添加用户信息
        if user_info:
            log_data["user_info"] = user_info

        # 格式化并记录日志
        access_logger.info(format_log_data(log_data))

        # 在响应头中添加处理耗时
        response.headers["X-Process-Time"] = f"{process_time:.4f}"

        return response
