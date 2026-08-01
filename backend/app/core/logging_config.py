"""
日志配置模块

提供结构化 JSON 日志格式，统一 RequestID，适合生产环境使用
"""
import json
import logging
import sys
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from logging.handlers import TimedRotatingFileHandler

from app.core.config import settings


class JsonFormatter(logging.Formatter):
    """
    结构化 JSON 日志格式化器
    """

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # 添加异常信息
        if record.exc_info:
            log_data["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "stack": traceback.format_exception(*record.exc_info),
            }

        # 添加 extra 中的所有字段
        if hasattr(record, "__dict__"):
            # 遍历 record 的 __dict__，找到我们需要的字段
            extra_keys = [
                "request_id", "user", "request", "response",
                "error_type", "error_code", "validation_errors",
            ]

            for key in extra_keys:
                if key in record.__dict__:
                    log_data[key] = record.__dict__[key]

        return json.dumps(log_data, ensure_ascii=False)


def get_request_id() -> str:
    """
    生成或获取当前 RequestID（简化版本，实际项目可能需要更复杂的上下文管理）
    """
    return str(uuid.uuid4())


def setup_app_logger() -> logging.Logger:
    """
    配置并返回应用日志记录器
    """
    logger = logging.getLogger("app")
    logger.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
    logger.propagate = False  # 防止向上传播到 root logger

    # 清空现有 handlers
    if logger.handlers:
        logger.handlers.clear()

    formatter = JsonFormatter()

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件 handler（按时间滚动，自动压缩）
    log_dir = Path(settings.LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)

    file_handler = ArchivedTimedRotatingFileHandler(
        str(log_dir / "app.log"),
        when=settings.LOG_ROTATION_WHEN,
        backupCount=settings.LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def setup_access_logger() -> logging.Logger:
    """
    配置并返回访问日志记录器
    """
    logger = logging.getLogger("access")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # 清空现有 handlers
    if logger.handlers:
        logger.handlers.clear()

    formatter = JsonFormatter()

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件 handler
    log_dir = Path(settings.LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)

    file_handler = ArchivedTimedRotatingFileHandler(
        str(log_dir / "access.log"),
        when=settings.LOG_ROTATION_WHEN,
        backupCount=settings.LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


class ArchivedTimedRotatingFileHandler(TimedRotatingFileHandler):
    """
    增强版的时间滚动日志 handler，支持自动压缩归档和数量限制
    """

    def __init__(
        self,
        filename: str,
        when: str = "midnight",
        interval: int = 1,
        backupCount: int = 30,
        encoding: str = "utf-8",
        compress: bool = True,
    ):
        super().__init__(
            filename=filename,
            when=when,
            interval=interval,
            backupCount=backupCount,
            encoding=encoding,
        )
        self.compress = compress

    def _compress_log(self, source: Path, target: Path):
        """压缩日志文件为 gzip 格式"""
        import gzip
        import shutil

        if source.exists():
            with open(source, 'rb') as f_in:
                with gzip.open(target, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            source.unlink()

    def _cleanup_old_logs(self):
        """清理超过数量限制的旧日志文件"""
        log_dir = Path(self.baseFilename).parent
        base_name = Path(self.baseFilename).name

        log_files = []
        for f in log_dir.glob(f"{base_name}*"):
            if f != Path(self.baseFilename):
                log_files.append(f)

        if len(log_files) > self.backupCount:
            log_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            for f in log_files[self.backupCount:]:
                try:
                    f.unlink()
                except Exception:
                    pass

    def doRollover(self):
        """执行滚动"""
        super().doRollover()

        log_dir = Path(self.baseFilename).parent
        base_name = Path(self.baseFilename).name

        if self.compress:
            for f in log_dir.glob(f"{base_name}*"):
                if f == Path(self.baseFilename):
                    continue
                if f.suffix == ".gz":
                    continue

                gz_file = f.with_suffix(f.suffix + ".gz")
                if not gz_file.exists():
                    self._compress_log(f, gz_file)

        self._cleanup_old_logs()


# 初始化 logger
app_logger = setup_app_logger()
access_logger = setup_access_logger()
