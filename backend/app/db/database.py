import logging
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


def _build_engine():
    """
    Use PostgreSQL when DATABASE_URL is reachable (e.g. Docker Compose stack),
    and gracefully fall back to a persistent local SQLite database for local dev.
    """
    db_url = (settings.database_url or "").strip()
    if db_url.startswith("postgresql"):
        try:
            pg_engine = create_engine(db_url, pool_pre_ping=True, connect_args={"connect_timeout": 2})
            with pg_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Connected to PostgreSQL database.")
            return pg_engine, "postgresql"
        except Exception as exc:
            logger.info("PostgreSQL unreachable (%s); falling back to local SQLite.", exc.__class__.__name__)

    sqlite_path = Path(__file__).resolve().parents[2] / "fitcoach.db"
    sqlite_url = f"sqlite:///{sqlite_path.as_posix()}"
    sqlite_engine = create_engine(sqlite_url, connect_args={"check_same_thread": False})
    logger.info("Using persistent local SQLite database: %s", sqlite_path)
    return sqlite_engine, "sqlite"


engine, DB_BACKEND = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
