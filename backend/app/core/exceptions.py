from dataclasses import dataclass
import traceback
import json

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging_config import app_logger
from app.utils.log_utils import extract_user_info_from_request, format_log_data


@dataclass(frozen=True)
class ErrorCode:
    """统一错误码定义"""
    http_status: int  # HTTP 状态码
    code: int  # 业务错误码
    message: str  # 错误消息


class AppErrorCode:
    """所有业务错误码常量"""
    # 400 Bad Request
    USER_EXISTS = ErrorCode(400, 4002, "邮箱或用户名已存在")
    INVALID_FILE_TYPE = ErrorCode(400, 4003, "不支持的文件类型")
    FILE_PROCESS_ERROR = ErrorCode(400, 4004, "文件处理失败")
    FILE_TOO_LARGE = ErrorCode(400, 4005, "文件大小超出限制")
    FILE_INVALID = ErrorCode(400, 4006, "文件无效或已损坏")
    FILE_NO_VALID_CONTENT = ErrorCode(400, 4007, "文件无有效内容")
    KB_ID_REQUIRED = ErrorCode(400, 4008, "知识库ID是必填项")

    # 401 Unauthorized
    INVALID_TOKEN = ErrorCode(401, 4010, "认证信息无效")
    USER_NOT_FOUND = ErrorCode(401, 4011, "用户不存在")
    INVALID_CREDENTIALS = ErrorCode(401, 4012, "账号或密码错误")

    # 403 Forbidden
    USER_DISABLED = ErrorCode(403, 4030, "用户已被禁用")
    PERMISSION_DENIED = ErrorCode(403, 4031, "当前账号缺少访问权限")

    # 404 Not Found
    USER_NOT_EXIST = ErrorCode(404, 4041, "用户不存在")
    ROLE_NOT_FOUND = ErrorCode(404, 4042, "角色不存在")
    PERMISSION_NOT_FOUND = ErrorCode(404, 4043, "权限不存在")
    FILE_NOT_FOUND = ErrorCode(404, 4044, "文件不存在")


class AppException(HTTPException):
    def __init__(self, status_code, message, code=4000):
        super().__init__(status_code=status_code, detail=message)
        self.error_code = code

    @classmethod
    def from_error(cls, error):
        """从预定义的 ErrorCode 创建异常实例"""
        return cls(status_code=error.http_status, code=error.code, message=error.message)


async def get_request_details(request):
    """
    从请求中获取详细信息用于日志记录
    """
    details = {
        "method": request.method,
        "path": request.url.path,
        "query_params": dict(request.query_params),
        "client_ip": request.client.host if request.client else "unknown",
    }
    
    # 尝试获取请求体
    try:
        content_type = request.headers.get("Content-Type", "")
        if "application/json" in content_type.lower():
            # 注意：这里我们不直接读取请求体，因为可能已被消费
            # 所以只记录内容类型
            details["content_type"] = content_type
    except Exception:
        pass
    
    # 提取用户信息
    user_info = extract_user_info_from_request(request)
    if user_info:
        details["user_info"] = user_info
    
    return details


def _validation_error_payload(exc):
    return [
        {
            "field": ".".join(str(item) for item in error["loc"]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]


async def app_exception_handler(request, exc):
    request_details = await get_request_details(request)
    log_data = {
        "error_type": "业务异常",
        "error_code": exc.error_code,
        "status_code": exc.status_code,
        "message": exc.detail,
        "request": request_details,
    }
    app_logger.warning(format_log_data(log_data))
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": exc.error_code,
            "message": exc.detail,
            "data": None,
        },
    )


async def http_exception_handler(request, exc):
    request_details = await get_request_details(request)
    log_data = {
        "error_type": "HTTP 异常",
        "status_code": exc.status_code,
        "message": str(exc.detail),
        "request": request_details,
    }
    app_logger.warning(format_log_data(log_data))
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.status_code, "message": str(exc.detail), "data": None},
    )


async def validation_exception_handler(request, exc):
    request_details = await get_request_details(request)
    log_data = {
        "error_type": "请求参数校验失败",
        "validation_errors": exc.errors(),
        "request": request_details,
    }
    app_logger.warning(format_log_data(log_data))
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "code": 4220,
            "message": "请求参数校验失败",
            "data": _validation_error_payload(exc),
        },
    )


async def unhandled_exception_handler(request, exc):
    request_details = await get_request_details(request)
    log_data = {
        "error_type": "未处理的服务器异常",
        "exception": str(exc),
        "stack_trace": traceback.format_exc(),
        "request": request_details,
    }
    app_logger.error(format_log_data(log_data))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"code": 5000, "message": f"服务器内部异常: {exc}", "data": None},
    )


def register_exception_handlers(app):
    app.add_exception_handler(AppException, app_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
