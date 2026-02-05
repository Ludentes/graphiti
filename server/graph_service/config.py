from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict  # type: ignore


class Settings(BaseSettings):
    # LLM
    openai_api_key: str = Field(default='ollama')
    openai_base_url: str | None = Field(None)
    model_name: str | None = Field(None)
    small_model_name: str | None = Field(None)
    embedding_model_name: str | None = Field(None)
    embedder_base_url: str | None = Field(None)
    embedder_api_key: str | None = Field(None)

    # FalkorDB (replaces Neo4j)
    falkordb_uri: str = Field(default='redis://localhost:6379')
    falkordb_database: str = Field(default='galatea_memory')

    # Concurrency
    semaphore_limit: int = Field(default=10)

    model_config = SettingsConfigDict(env_file='.env', extra='ignore')


@lru_cache
def get_settings():
    return Settings()  # type: ignore[call-arg]


ZepEnvDep = Annotated[Settings, Depends(get_settings)]
