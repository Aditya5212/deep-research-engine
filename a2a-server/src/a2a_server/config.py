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

    # DeepSeek API (active model)
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    deepseek_api_key: str = ""
    deepseek_max_tokens: int = 8192

    # NVIDIA NIM (optional / legacy)
    nvidia_qwen_api_key: str = ""
    nvidia_api_key: str = ""
    nvidia_model: str = "qwen/qwen4-35b-a3b"
    nvidia_max_completion_tokens: int = 1024

    # Tavily (passed through to MCP server)
    tavily_api_key: str = ""

    # Standalone MCP server URLs
    mcp_server_url: str = "http://localhost:8001/mcp"
    mcp_plugin_server_url: str = "http://localhost:8001"

    # Kafka event streaming
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_events_topic: str = "research.events"
    kafka_dlq_topic: str = "research.events.dlq"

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
