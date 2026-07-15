"""Application settings: from Azure Key Vault on Azure App Service, or from `.env` locally."""

from __future__ import annotations

from functools import lru_cache

from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient
from loguru import logger
from pydantic_settings import BaseSettings, SettingsConfigDict

# Maps a Settings field name to the secret name it's stored under in Key Vault.
# These are required for core functionality; missing ones are logged as errors.
_KEY_VAULT_SECRET_NAMES: dict[str, str] = {
    "github_token": "github-token",
    "nvidia_api_key": "nvidia-api-key",
    "admin_secret": "admin-secret",
    "vercel_api_token": "vercel-api-token",
}

# Optional secrets: missing ones just mean the related feature (tracing) is off.
_OPTIONAL_KEY_VAULT_SECRET_NAMES: dict[str, str] = {
    "langfuse_secret_key": "langfuse-secret-key",
}


class Settings(BaseSettings):
    """Runtime configuration for the portfolio bot.

    Non-secret fields are always read from the environment/`.env`. Secret
    fields are overlaid from Azure Key Vault when `azure_key_vault_url` is
    set (i.e. on Azure App Service with a Managed Identity granted
    `Key Vault Secrets User` on the vault); otherwise they fall back to
    the environment/`.env`, which is all local development needs.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_title: str = "Portfolio Admin Agent"
    repo_name: str = "Amrutha0401/portfolio"
    nvidia_model: str = "nvidia/nemotron-3-super-120b-a12b"
    azure_key_vault_url: str = ""

    vercel_project_id: str = ""
    vercel_team_id: str = ""

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"

    github_token: str = ""
    nvidia_api_key: str = ""
    admin_secret: str = ""
    vercel_api_token: str = ""

    def model_post_init(self, __context: object) -> None:
        """Overlay Key Vault secrets (if configured) and warn on anything still missing."""
        if self.azure_key_vault_url:
            self._load_secrets_from_key_vault(_KEY_VAULT_SECRET_NAMES)
            self._load_secrets_from_key_vault(_OPTIONAL_KEY_VAULT_SECRET_NAMES)
        for field_name in _KEY_VAULT_SECRET_NAMES:
            if getattr(self, field_name):
                logger.info("Secret loaded", field=field_name)
            else:
                logger.error("Missing required secret", field=field_name)

    def _load_secrets_from_key_vault(self, secret_names: dict[str, str]) -> None:
        """Fetch each secret in `secret_names` from Key Vault, overwriting env values."""
        try:
            client = SecretClient(
                vault_url=self.azure_key_vault_url,
                credential=DefaultAzureCredential(),
            )
            for field_name, secret_name in secret_names.items():
                value = client.get_secret(secret_name).value
                if value:
                    setattr(self, field_name, value)
            logger.info("Loaded secrets from Azure Key Vault", vault_url=self.azure_key_vault_url)
        except Exception as exc:
            logger.warning(
                "Azure Key Vault unavailable, falling back to environment/.env values",
                error=str(exc),
            )


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide cached Settings instance."""
    return Settings()
