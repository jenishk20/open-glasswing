"""Environment-backed settings for Open-Glasswing."""

from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Fireworks AI
    fireworks_api_key: str = Field(default="", alias="FIREWORKS_API_KEY")
    fireworks_account_id: str = Field(default="", alias="FIREWORKS_ACCOUNT_ID")
    fireworks_base_model: str = Field(
        default="accounts/fireworks/models/inkling-2-small",
        alias="FIREWORKS_BASE_MODEL",
    )
    fireworks_training_tier: str = Field(default="free", alias="FIREWORKS_TRAINING_TIER")

    # Modal
    modal_token_id: str = Field(default="", alias="MODAL_TOKEN_ID")
    modal_token_secret: str = Field(default="", alias="MODAL_TOKEN_SECRET")
    modal_app_name: str = Field(default="open-glasswing-verifier", alias="MODAL_APP_NAME")

    # WhiteCircle
    whitecircle_api_key: str = Field(default="", alias="WHITECIRCLE_API_KEY")
    whitecircle_environment_id: str = Field(default="", alias="WHITECIRCLE_ENVIRONMENT_ID")
    whitecircle_region: str = Field(default="us", alias="WHITECIRCLE_REGION")
    whitecircle_enabled: bool = Field(default=True, alias="WHITECIRCLE_ENABLED")

    # GitHub & Hugging Face
    github_token: str = Field(default="", alias="GITHUB_TOKEN")
    hf_token: str = Field(default="", alias="HF_TOKEN")

    # Optional frontier eval baselines
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")

    def has_modal_auth(self) -> bool:
        if self.modal_token_id and self.modal_token_secret:
            return True
        return Path.home().joinpath(".modal.toml").exists()

    def key_status(self) -> list[tuple[str, bool, str]]:
        def _is_set(val: str, placeholder_prefix: str = "") -> bool:
            if not val:
                return False
            if "your_" in val or val.endswith("_here"):
                return False
            if placeholder_prefix and val == placeholder_prefix:
                return False
            return True

        return [
            ("FIREWORKS_API_KEY", _is_set(self.fireworks_api_key), "Required (free RL till Jan 7)"),
            ("MODAL auth (.env or ~/.modal.toml)", self.has_modal_auth(), "Required (sandboxes & distillation)"),
            ("WHITECIRCLE_API_KEY", _is_set(self.whitecircle_api_key), "Required (defensive policy gate)"),
            ("WHITECIRCLE_ENVIRONMENT_ID", _is_set(self.whitecircle_environment_id), "Required (WhiteCircle env)"),
            ("GITHUB_TOKEN", _is_set(self.github_token), "Recommended (5000 req/hr CVE mining)"),
            ("HF_TOKEN", _is_set(self.hf_token), "Recommended (PatchEval & release)"),
            ("ANTHROPIC_API_KEY", _is_set(self.anthropic_api_key), "Optional (frontier baseline eval)"),
            ("OPENAI_API_KEY", _is_set(self.openai_api_key), "Optional (frontier baseline eval)"),
        ]


def get_settings() -> Settings:
    return Settings()
