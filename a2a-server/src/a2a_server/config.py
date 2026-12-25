import logging
from dotenv import load_dotenv
from pydantic import computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env from the current directory or parent workspace root before reading settings.
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Google / Gemini
    google_api_key: str = ""

    # NVIDIA NIM
    nvidia_api_key: str = ""

    # Tavily (passed through to MCP server)
    tavily_api_key: str = ""

    # Standalone MCP server URL
    mcp_server_url: str = "http://localhost:8001/mcp"

    # Server
    host: str = "0.0.0.0"
    port: int = 8002
    agent_url: str = "http://localhost:8002/agent/"

    # Postgres — individual vars matching root .env & docker-compose
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"
    postgres_db: str = "deep_research"
    postgres_host: str = "localhost"
    postgres_port: str = "5432"

    # Log level
    log_level: str = "INFO"

    @computed_field
    @property
    def db_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
