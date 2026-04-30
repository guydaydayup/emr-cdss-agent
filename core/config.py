# ============================================================
# 电子病历结构化与临床辅助决策 Agent 系统
# ============================================================

"""
核心配置模块，统一管理所有配置项。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class LLMSettings(BaseSettings):
    """LLM 大模型配置"""

    api_base: str = Field(default="http://localhost:8001/v1", alias="LLM_API_BASE")
    api_key: str = Field(default="sk-placeholder", alias="LLM_API_KEY")
    model_name: str = Field(default="gpt-4o", alias="LLM_MODEL_NAME")
    temperature: float = Field(default=0.1, alias="LLM_TEMPERATURE", ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, alias="LLM_MAX_TOKENS", ge=1, le=128000)

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


class EmbeddingSettings(BaseSettings):
    """Embedding 模型配置"""

    model_name: str = Field(
        default="BAAI/bge-large-zh-v1.5", alias="EMBEDDING_MODEL_NAME"
    )
    device: Literal["cpu", "cuda"] = Field(default="cpu", alias="EMBEDDING_DEVICE")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


class OCRSettings(BaseSettings):
    """OCR 识别配置"""

    use_gpu: bool = Field(default=False, alias="OCR_USE_GPU")
    lang: str = Field(default="ch", alias="OCR_LANG")
    det_model_dir: str = Field(default="./models/ocr_det", alias="OCR_DET_MODEL_DIR")
    rec_model_dir: str = Field(default="./models/ocr_rec", alias="OCR_REC_MODEL_DIR")
    cls_model_dir: str = Field(default="./models/ocr_cls", alias="OCR_CLS_MODEL_DIR")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


class VectorDBSettings(BaseSettings):
    """向量数据库配置"""

    persist_dir: str = Field(default="./data/chroma_db", alias="CHROMA_PERSIST_DIR")
    collection_name: str = Field(
        default="clinical_guidelines", alias="CHROMA_COLLECTION_NAME"
    )

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


class ServerSettings(BaseSettings):
    """服务配置"""

    host: str = Field(default="0.0.0.0", alias="SERVER_HOST")
    port: int = Field(default=8000, alias="SERVER_PORT", ge=1, le=65535)
    workers: int = Field(default=4, alias="SERVER_WORKERS", ge=1)
    api_prefix: str = Field(default="/api/v1", alias="API_PREFIX")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


class LogSettings(BaseSettings):
    """日志配置"""

    level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_file: str = Field(default="./logs/app.log", alias="LOG_FILE")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


class UploadSettings(BaseSettings):
    """文件上传配置"""

    upload_dir: str = Field(default="./data/uploads", alias="UPLOAD_DIR")
    max_upload_size: str = Field(default="50MB", alias="MAX_UPLOAD_SIZE")
    allowed_extensions: str = Field(
        default=".jpg,.jpeg,.png,.bmp,.tiff,.pdf,.doc,.docx",
        alias="ALLOWED_EXTENSIONS",
    )

    @field_validator("allowed_extensions")
    @classmethod
    def parse_extensions(cls, v: str) -> list[str]:
        return [ext.strip() for ext in v.split(",") if ext.strip()]

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


class Settings(BaseSettings):
    """全局配置聚合"""

    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    ocr: OCRSettings = Field(default_factory=OCRSettings)
    vector_db: VectorDBSettings = Field(default_factory=VectorDBSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    log: LogSettings = Field(default_factory=LogSettings)
    upload: UploadSettings = Field(default_factory=UploadSettings)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# 全局单例
def get_settings() -> Settings:
    """获取全局配置单例"""
    return Settings()
