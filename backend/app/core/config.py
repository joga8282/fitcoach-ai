import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "development")
    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("APP_PORT", "8000"))
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")
    database_url: str = os.getenv("DATABASE_URL", "")
    redis_url: str = os.getenv("REDIS_URL", "")
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    active_model_path: str = os.getenv("ACTIVE_MODEL_PATH", "./ml/models/squat_lgbm.onnx")
    active_model_meta_path: str = os.getenv("ACTIVE_MODEL_META_PATH", "./ml/models/squat_multilabel_meta.json")


settings = Settings()
