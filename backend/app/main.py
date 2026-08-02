import asyncio
import platform
import traceback
import atexit
from contextlib import asynccontextmanager

# 禁用 PyTorch Dynamo 的 atexit 回调，避免 Ctrl+C 时的警告
try:
    import torch._dynamo.utils
    torch._dynamo.utils.dump_compile_times = lambda: None
    # 或者直接移除 atexit 注册
    for func in atexit._exithandlers.copy():
        if func and hasattr(func[0], '__name__') and 'dump_compile_times' in func[0].__name__:
            try:
                atexit.unregister(func[0])
            except Exception:
                pass
except Exception:
    pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging_config import app_logger
from app.db.init_db import initialize_with_retry
from app.db.session import engine
from app.middlewares import AccessLogMiddleware


# Windows 上必须使用 SelectorEventLoop，避免和 asyncpg 兼容性问题
# ProactorEventLoop 在 Windows 上会导致连接重置 (WinError 64/10054)
if platform.system() == "Windows":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def create_safe_background_task(coro, name):
    """
    创建安全的后台任务，确保异常不会被吞掉，而是打印完整堆栈
    """
    async def wrapped():
        try:
            await coro
        except asyncio.CancelledError:
            app_logger.info(f"后台任务 '{name}' 已取消")
            raise
        except Exception as e:
            app_logger.error(f"后台任务 '{name}' 异常: {str(e)}\n{traceback.format_exc()}")
    return wrapped()



async def background_initialization():
    """后台初始化任务，不阻塞应用启动"""
    try:
        db_success = await initialize_with_retry(max_retries=5, retry_delay=2)
        if db_success:
            app_logger.info("数据库初始化完成")
        else:
            app_logger.error("数据库初始化失败，将在首次请求时尝试")
    except Exception:
        app_logger.error("后台初始化异常:\n%s", traceback.format_exc())


@asynccontextmanager
async def lifespan(_: FastAPI):
    # 启动后台任务
    init_task = asyncio.create_task(
        create_safe_background_task(background_initialization(), "系统初始化")
    )

    yield

    # 优雅关闭阶段
    app_logger.info("正在关闭后台任务...")

    # 先取消后台任务
    init_task.cancel()

    # 等待任务完成，但设置超时，避免无限等待
    tasks = [(init_task, "系统初始化任务")]
    for task, task_name in tasks:
        try:
            # 使用 asyncio.wait_for 来设置超时
            await asyncio.wait_for(task, timeout=2.0)
        except asyncio.CancelledError:
            app_logger.info(f"{task_name} 已优雅取消")
        except asyncio.TimeoutError:
            app_logger.warning(f"{task_name} 等待超时，强制关闭")
        except Exception as e:
            app_logger.error(f"{task_name}关闭时出错: {str(e)}")

    app_logger.info("所有后台任务已关闭")

    # 释放数据库连接池 - 添加错误处理和超时保护
    try:
        app_logger.info("正在释放数据库连接池...")
        # 添加超时保护，避免长时间阻塞
        await asyncio.wait_for(engine.dispose(), timeout=5.0)
        app_logger.info("数据库连接池已成功释放")
    except asyncio.TimeoutError:
        app_logger.warning("释放数据库连接池超时")
    except Exception as e:
        # 捕获所有异常，避免关闭过程崩溃
        app_logger.debug(f"释放数据库连接池时出错（已忽略）: {str(e)}")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        debug=settings.DEBUG,
        lifespan=lifespan,
    )

    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.API_V1_PREFIX)

    app_logger.info(
        "Application started | debug=%s | docs=http://localhost:8000/docs",
        settings.DEBUG,
    )
    app_logger.info("后台初始化任务正在进行中...")
    return app


app = create_app()