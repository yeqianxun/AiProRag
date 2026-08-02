"""
BGEM3 向量服务客户端
用于调用本地部署的 BGEM3 向量服务 API
"""

import httpx
from typing import List, Dict, Any
from app.core.config import settings
from app.core.logging_config import app_logger

# 使用配置中的服务地址
EMBEDDING_SERVER_URL = settings.BGEM3_SERVICE_URL
BATCH_SIZE = 16   # 和服务端MAX_BATCH_SIZE保持一致
HTTP_TIMEOUT = 30.0 # 超时放大到30秒

async def get_embeddings(texts: list[str], is_query: bool = False):
    """
    批量获取文本的嵌入向量，带详细的进度日志

    Args:
        texts: 文本列表
        is_query: 是否为查询文本

    Returns:
        (dense_vectors, sparse_vectors) 元组
    """
    total_texts = len(texts)
    num_batches = (total_texts + BATCH_SIZE - 1) // BATCH_SIZE

    log_data = {
        "text_type": "query" if is_query else "document",
        "total_texts": total_texts,
        "batch_size": BATCH_SIZE,
        "num_batches": num_batches,
    }
    app_logger.info(f"开始向量化 | 文本数={total_texts} | 批次={num_batches}", extra=log_data)

    all_dense = []
    all_sparse = []
    completed_batches = 0

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        # 分片请求
        for start in range(0, total_texts, BATCH_SIZE):
            batch_end = min(start + BATCH_SIZE, total_texts)
            batch = texts[start: batch_end]
            current_batch_idx = completed_batches + 1
            batch_size = len(batch)

            batch_log = {
                "batch": current_batch_idx,
                "total_batches": num_batches,
                "batch_size": batch_size,
                "progress": f"{batch_end}/{total_texts}"
            }
            app_logger.debug(f"处理批次 {current_batch_idx}/{num_batches} | 文本={batch_size}", extra=batch_log)

            payload = {
                "texts": batch,
                "is_query": is_query
            }
            try:
                resp = await client.post(EMBEDDING_SERVER_URL, json=payload)
                resp.raise_for_status()
                data = resp.json()
                all_dense.extend(data["dense_vecs"])
                all_sparse.extend(data["sparse_weights"])
                completed_batches += 1

                # 每完成几个批次记录一下进度
                if current_batch_idx % 5 == 0 or current_batch_idx == num_batches:
                    progress_pct = int((completed_batches / num_batches) * 100)
                    progress_log = {
                        "completed_batches": completed_batches,
                        "total_batches": num_batches,
                        "progress_percent": progress_pct,
                    }
                    app_logger.info(f"向量化进度 | {progress_pct}% | {completed_batches}/{num_batches}批次", extra=progress_log)

            except Exception as e:
                error_log = {
                    "batch": current_batch_idx,
                    "error": str(e),
                    "text_range": f"{start+1}-{batch_end}"
                }
                app_logger.error(f"批次 {current_batch_idx} 向量化失败: {e}", extra=error_log, exc_info=True)
                raise

    final_log = {
        "total_texts": total_texts,
        "num_batches": num_batches,
        "success": len(all_dense) == total_texts
    }
    app_logger.info(f"向量化完成 | 成功处理 {len(all_dense)}/{total_texts} 文本", extra=final_log)

    # 如果你只需要稠密向量返回all_dense；混合检索稠密+稀疏都保存入库
    return all_dense, all_sparse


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
