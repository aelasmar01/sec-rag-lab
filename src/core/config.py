from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = Field(default="dev", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    database_url: str = Field(
        default="postgresql+psycopg://secrag:secrag@localhost:5432/secrag",
        alias="DATABASE_URL",
    )
    test_database_url: str = Field(
        default="postgresql+psycopg://secrag:secrag@localhost:5432/secrag_test",
        alias="TEST_DATABASE_URL",
    )

    raw_data_dir: Path = Field(default=Path("data/raw"), alias="RAW_DATA_DIR")
    default_chunk_strategy: str = Field(default="section-aware", alias="DEFAULT_CHUNK_STRATEGY")
    chunk_size: int = Field(default=220, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=40, alias="CHUNK_OVERLAP")
    ingest_min_text_length: int = Field(default=40, alias="INGEST_MIN_TEXT_LENGTH")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_embed_model: str = Field(default="text-embedding-3-large", alias="OPENAI_EMBED_MODEL")
    openai_chat_model: str = Field(default="gpt-4.1-mini", alias="OPENAI_CHAT_MODEL")
    embedding_provider: str = Field(default="openai", alias="EMBEDDING_PROVIDER")
    embedding_dimensions: int = Field(default=3072, alias="EMBEDDING_DIMENSIONS")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
