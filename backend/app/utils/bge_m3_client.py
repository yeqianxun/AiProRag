"""
BGEM3 向量服务客户端
用于调用本地部署的 BGEM3 向量服务 API
"""

import httpx
from typing import List, Dict, Any
from app.core.config import settings

logger = __import__('app.core.logging_config').core.logging_config.app_logger


async def get_embeddings(
    texts: List[str],
    is_query: bool = False
) -> List[List[float]]:
    """
    调用 BGEM3 向量服务获取文本嵌入向量

    Args:
        texts: 要嵌入的文本列表
        is_query: 是否为查询文本（会影响前缀处理）

    Returns:
        嵌入向量列表，每个向量是一个 float 列表
    """
    payload = {
        "texts": texts,
        "is_query": is_query
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                settings.BGEM3_SERVICE_URL,
                json=payload
            )
            response.raise_for_status()  # 抛出 HTTP 错误
            result = response.json()

            # 返回密集向量（dense_vecs），这是我们需要存储和检索的
            return result.get("dense_vecs", [])

    except httpx.HTTPError as e:
        logger.error(f"调用 BGEM3 向量服务失败: {e}")
        raise RuntimeError(f"向量服务调用失败: {str(e)}") from e
    except Exception as e:
        logger.error(f"获取向量失败: {e}", exc_info=True)
        raise RuntimeError(f"获取向量失败: {str(e)}") from e


async def get_embedding(
    text: str,
    is_query: bool = True
) -> List[float]:
    """
    调用 BGEM3 向量服务获取单个文本的嵌入向量

    Args:
        text: 要嵌入的文本
        is_query: 是否为查询文本

    Returns:
        嵌入向量，一个 float 列表
    """
    embeddings = await get_embeddings([text], is_query)
    if embeddings:
        return embeddings[0]
    raise RuntimeError("未获取到向量结果")
