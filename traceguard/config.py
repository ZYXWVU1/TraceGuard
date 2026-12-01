from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TRACEGUARD_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    data_dir: Path = Path(".traceguard_data")
    vlm_api_key: SecretStr | None = None
    vlm_base_url: str = "https://api.openai.com/v1"
    vlm_model: str = "gpt-4o-mini"
    navigation_timeout_ms: int = Field(default=10_000, gt=0)
    vlm_timeout_s: float = Field(default=30.0, gt=0)
    max_steps: int = Field(default=18, gt=0)
