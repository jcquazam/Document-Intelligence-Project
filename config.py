"""Application configuration from the environment and .env. Credentials are never printed."""

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
ENV_FILE = BASE_DIR / ".env"
ENV_EXAMPLE = BASE_DIR / ".env.example"
DEFAULT_MODEL = "gemini-flash-latest"
# Project-local Tesseract installed from conda-forge (see README).
LOCAL_TESSERACT = BASE_DIR / ".ocr-env" / "env" / "bin" / "tesseract"


class ConfigError(Exception):
    """Configuration is missing or unsupported."""


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)  # kept out of logs and tracebacks
    model: str = DEFAULT_MODEL
    use_vertexai: bool = False

    def require_api_key(self) -> str:
        if self.use_vertexai:
            raise ConfigError("Only the Gemini API is supported: set GOOGLE_GENAI_USE_VERTEXAI=FALSE.")
        if not self.api_key:
            raise ConfigError("GOOGLE_API_KEY is not set. Set it in the environment or in the .env file in the project folder.")
        return self.api_key


def ensure_env_file(env_file: Path = ENV_FILE, example: Path = ENV_EXAMPLE) -> bool:
    """Create .env (owner-readable only) from the example. Never overwrites.

    Container images ship without the example: settings then come from the
    environment alone and no file is written.
    """
    if env_file.exists() or not example.is_file():
        return False
    shutil.copyfile(example, env_file)
    env_file.chmod(0o600)
    return True


def find_tesseract() -> str:
    """TESSERACT_CMD if set, else the project-local binary, else the one on PATH."""
    override = os.environ.get("TESSERACT_CMD", "").strip()
    if override:
        return override
    return str(LOCAL_TESSERACT) if LOCAL_TESSERACT.is_file() else "tesseract"


def load_settings(env_file: Path = ENV_FILE) -> Settings:
    """Read settings. Variables already set in the environment take priority."""
    ensure_env_file(env_file)
    load_dotenv(env_file, override=False)
    return Settings(
        api_key=os.environ.get("GOOGLE_API_KEY", "").strip(),
        model=os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL,
        use_vertexai=os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "FALSE").strip().upper()
        in ("TRUE", "1"),
    )
