"""Configuration management for the exoplanet prediction backend service."""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import json
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for individual models."""

    path: Optional[str] = None
    aligner_path: Optional[str] = None
    threshold: float = 0.5
    batch_size: int = 1024
    enabled: bool = True

    def validate(self) -> None:
        """Validate the model configuration."""
        if self.enabled and self.path:
            if not Path(self.path).exists():
                raise ValueError(f"Model path does not exist: {self.path}")
        if self.aligner_path and not Path(self.aligner_path).exists():
            raise ValueError(f"Aligner path does not exist: {self.aligner_path}")
        if not 0 <= self.threshold <= 1:
            raise ValueError(f"Threshold must be between 0 and 1, got {self.threshold}")
        if self.batch_size <= 0:
            raise ValueError(f"Batch size must be positive, got {self.batch_size}")


@dataclass
class APIConfig:
    """Configuration for API settings."""

    host: str = "0.0.0.0"
    port: int = 5000
    debug: bool = False
    max_file_size: int = 100 * 1024 * 1024  # 100MB default
    allowed_extensions: list[str] = field(default_factory=lambda: [".csv", ".zip"])
    enable_cors: bool = True
    cors_origins: str = "*"
    request_timeout: int = 300  # seconds

    def validate(self) -> None:
        """Validate the API configuration."""
        if not 0 < self.port <= 65535:
            raise ValueError(f"Port must be between 1 and 65535, got {self.port}")
        if self.max_file_size <= 0:
            raise ValueError(f"Max file size must be positive, got {self.max_file_size}")
        if self.request_timeout <= 0:
            raise ValueError(f"Request timeout must be positive, got {self.request_timeout}")


@dataclass
class LoggingConfig:
    """Configuration for logging settings."""

    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: Optional[str] = "logs/app.log"
    max_bytes: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5
    enable_console: bool = True
    enable_file: bool = True

    def validate(self) -> None:
        """Validate the logging configuration."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.level.upper() not in valid_levels:
            raise ValueError(f"Invalid log level: {self.level}. Must be one of {valid_levels}")
        if self.max_bytes <= 0:
            raise ValueError(f"Max bytes must be positive, got {self.max_bytes}")
        if self.backup_count < 0:
            raise ValueError(f"Backup count must be non-negative, got {self.backup_count}")


@dataclass
class DataConfig:
    """Configuration for data processing settings."""

    fill_value: float = 0.0
    drop_inf: bool = True
    drop_nan: bool = False
    drop_constant_columns: bool = False
    max_rows: Optional[int] = None
    chunk_size: int = 10000

    def validate(self) -> None:
        """Validate the data configuration."""
        if self.chunk_size <= 0:
            raise ValueError(f"Chunk size must be positive, got {self.chunk_size}")
        if self.max_rows is not None and self.max_rows <= 0:
            raise ValueError(f"Max rows must be positive, got {self.max_rows}")


@dataclass
class Config:
    """Main configuration class."""

    api: APIConfig = field(default_factory=APIConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    models: Dict[str, ModelConfig] = field(default_factory=dict)

    def __post_init__(self):
        """Initialize default model configurations if not provided."""
        if not self.models:
            self.models = {
                "rf": ModelConfig(),
                "xgb": ModelConfig(),
                "nn": ModelConfig()
            }

    def validate(self) -> None:
        """Validate the entire configuration."""
        self.api.validate()
        self.logging.validate()
        self.data.validate()
        for name, model_config in self.models.items():
            try:
                model_config.validate()
            except ValueError as e:
                raise ValueError(f"Invalid configuration for model '{name}': {e}")

    @classmethod
    def from_file(cls, path: str) -> Config:
        """Load configuration from a JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Config:
        """Create configuration from a dictionary."""
        config = cls()

        if "api" in data:
            config.api = APIConfig(**data["api"])
        if "logging" in data:
            config.logging = LoggingConfig(**data["logging"])
        if "data" in data:
            config.data = DataConfig(**data["data"])
        if "models" in data:
            config.models = {
                name: ModelConfig(**model_data)
                for name, model_data in data["models"].items()
            }

        return config

    @classmethod
    def from_env(cls) -> Config:
        """Create configuration from environment variables."""
        config = cls()

        # API configuration from environment
        config.api.host = os.getenv("API_HOST", config.api.host)
        config.api.port = int(os.getenv("API_PORT", str(config.api.port)))
        config.api.debug = os.getenv("API_DEBUG", "false").lower() == "true"

        # Logging configuration from environment
        config.logging.level = os.getenv("LOG_LEVEL", config.logging.level)
        config.logging.file_path = os.getenv("LOG_FILE", config.logging.file_path)

        # Model paths from environment
        for model_name in ["rf", "xgb", "nn"]:
            model_path = os.getenv(f"MODEL_{model_name.upper()}_PATH")
            aligner_path = os.getenv(f"MODEL_{model_name.upper()}_ALIGNER_PATH")
            if model_path:
                config.models[model_name].path = model_path
            if aligner_path:
                config.models[model_name].aligner_path = aligner_path

        return config

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to a dictionary."""
        return {
            "api": self.api.__dict__,
            "logging": self.logging.__dict__,
            "data": self.data.__dict__,
            "models": {
                name: model.__dict__
                for name, model in self.models.items()
            }
        }

    def save(self, path: str) -> None:
        """Save configuration to a JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


# Default configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        # Try to load from file, then environment, then defaults
        config_file = os.getenv("CONFIG_FILE", "config.json")
        if Path(config_file).exists():
            _config = Config.from_file(config_file)
        else:
            _config = Config.from_env()
        _config.validate()
    return _config


def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _config
    config.validate()
    _config = config