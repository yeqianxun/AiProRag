"""
访问日志中间件

记录每个 HTTP 请求的详细信息，结构化 JSON 格式，统一 RequestID
"""
import re
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from app.core.logging_config import access_logger
from app.utils.log_utils import (
    extract_user_info_from_request, 
    get_request_summary,
    get_client_ip,
)


# 默认不需要记录访问日志的路径模式
DEFAULT_SKIP_PATTERNS = [
    r"^/health$",
    r"^/docs",
    r"^/redoc",
    r"^/openapi.json",
    r"^/metrics$",
]


class AccessLogMiddleware(BaseHTTPMiddleware):
    """HTTP 访问日志中间件"""

    def __init__(
        self,
        app: ASGIApp,
        skip_patterns: list[str] | None = None,
    ):
        super().__init__(app)
        self._skip_patterns = [
            re.compile(p) for p in (skip_patterns or DEFAULT_SKIP_PATTERNS)
        ]

    def _should_skip(self, path: str) -> bool:
        """判断指定路径是否需要跳过日志记录"""
        return any(pattern.search(path) for pattern in self._skip_patterns)

    async def dispatch(
        self,
        request: Request,
        call_next,
    ) -> Response:
        # 跳过不需要记录的路径
        if self._should_skip(request.url.path):
            return await call_next(request)
        
        # 生成 RequestID
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        
        start_time = time.perf_counter()
        
        # 获取用户信息
        user_info = extract_user_info_from_request(request)
        
        # 获取请求摘要（不消费请求体）
        request_summary = get_request_summary(request)
        
        # 执行请求
        response = await call_next(request)
        
        # 计算处理时间
        process_time_ms = (time.perf_counter() - start_time) * 1000
        
        # 构建访问日志数据
        log_record = {
            "request_id": request_id,
            "request": request_summary,
            "response": {
                "status_code": response.status_code,
                "process_time_ms": round(process_time_ms, 2),
            },
        }
        
        if user_info:
            log_record["user"] = user_info
        
        # 记录访问日志
        access_logger.info(
            f"{request.method} {request.url.path}",
            extra=log_record,
        )
        
        # 在响应头中返回 RequestID
        response.headers["X-Request-ID"] = request_id
        
        return response
