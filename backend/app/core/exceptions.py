"""
异常处理模块

统一异常处理，结构化 JSON 日志，包含完整堆栈
"""
import traceback
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging_config import app_logger
from app.utils.log_utils import extract_user_info_from_request, get_request_summary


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

    # 404 Not Found
    RESOURCE_NOT_FOUND = ErrorCode(404, 4040, "资源未找到")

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
    """业务异常"""
    def __init__(self, status_code: int, message: str, code: int = 4000):
        super().__init__(status_code=status_code, detail=message)
        self.error_code = code

    @classmethod
    def from_error(cls, error: ErrorCode) -> "AppException":
        return cls(status_code=error.http_status, code=error.code, message=error.message)


async def log_exception(request: Request, error_type: str, **kwargs):
    """
    通用异常日志记录函数

    Args:
        request: FastAPI 请求对象
        error_type: 错误类型标识
        **kwargs: 其他日志字段
    """
    # 获取 RequestID（优先从响应头获取，如果没有则临时生成）
    request_id = request.headers.get("X-Request-ID", "")

    # 获取用户信息和请求摘要
    user_info = extract_user_info_from_request(request)
    request_summary = get_request_summary(request)

    # 构建日志数据
    log_data = {
        "request_id": request_id,
        "error_type": error_type,
        "request": request_summary,
    }

    if user_info:
        log_data["user"] = user_info

    # 添加其他字段
    log_data.update(kwargs)

    return log_data


async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    """业务异常处理"""
    log_data = await log_exception(
        request,
        "business_exception",
        error_code=exc.error_code,
        status_code=exc.status_code,
        msg=exc.detail,
    )
    if "msg" in log_data:
        log_data["err_msg"] = log_data.pop("msg")
    app_logger.warning(exc.detail, extra=log_data)

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": exc.error_code,
            "message": exc.detail,
            "data": None,
        },
    )


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """HTTP 异常处理"""
    log_data = await log_exception(
        request,
        "http_exception",
        status_code=exc.status_code,
        message=str(exc.detail),
    )

    app_logger.warning(str(exc.detail), extra=log_data)

    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.status_code, "message": str(exc.detail), "data": None},
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """请求参数验证异常处理"""
    log_data = await log_exception(
        request,
        "validation_exception",
        validation_errors=exc.errors(),
    )

    app_logger.warning("请求参数验证失败", extra=log_data)

    def _validation_error_payload(exc):
        return [
            {
                "field": ".".join(str(item) for item in error["loc"]),
                "message": error["msg"],
                "type": error["type"],
            }
            for error in exc.errors()
        ]

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "code": 4220,
            "message": "请求参数校验失败",
            "data": _validation_error_payload(exc),
        },
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """未处理异常处理（包含完整堆栈）"""
    log_data = await log_exception(
        request,
        "unhandled_exception",
        message=str(exc),
        stack=traceback.format_exception(type(exc), exc, exc.__traceback__),
    )

    app_logger.error(f"未处理异常: {exc}", extra=log_data, exc_info=True)

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"code": 5000, "message": f"服务器内部异常: {exc}", "data": None},
    )


def register_exception_handlers(app: FastAPI):
    """注册异常处理器"""
    app.add_exception_handler(AppException, app_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
