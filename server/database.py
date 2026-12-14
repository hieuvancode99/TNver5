"""Database connection manager for TNver5 Cloud Monitoring Server (PostgreSQL 16 Docker primary)."""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from server.db_models import Base
from shared.config import DATABASE_URL, PROJECT_ROOT

logger = logging.getLogger("tnver5.database")


class DatabaseManager:
    """Manages SQLAlchemy 2.x Engine & Sessions against PostgreSQL (Docker) or SQLite (isolated tests)."""

    def __init__(self, database_url: Optional[str] = None, allow_sqlite_fallback: bool = True) -> None:
        self.requested_url = database_url or os.getenv("DATABASE_URL", DATABASE_URL)
        self.active_url = self.requested_url
        self.backend_name = "postgresql" if self.active_url.startswith("postgresql") else "sqlite"
        self.engine: Engine = self._init_engine(allow_sqlite_fallback)
        self.SessionLocal = sessionmaker(
            bind=self.engine, autoflush=False, autocommit=False, expire_on_commit=False
        )
        Base.metadata.create_all(bind=self.engine)

    def _create_engine(self, url: str) -> Engine:
        if url.startswith("sqlite"):
            return create_engine(url, connect_args={"check_same_thread": False}, future=True)
        return create_engine(
            url,
            pool_pre_ping=True,
            pool_size=8,
            max_overflow=12,
            connect_args={"connect_timeout": 4},
            future=True,
        )

    def _init_engine(self, allow_sqlite_fallback: bool) -> Engine:
        eng = self._create_engine(self.requested_url)
        try:
            with eng.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Database connected (%s): %s", self.backend_name, self._redact_url(self.active_url))
            return eng
        except Exception as exc:
            if not allow_sqlite_fallback or self.requested_url.startswith("sqlite"):
                raise
            fallback_dir = PROJECT_ROOT / "server_storage"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            fallback_url = f"sqlite:///{(fallback_dir / 'monitoring_fallback.db').as_posix()}"
            logger.warning(
                "PostgreSQL unreachable (%s). Start Docker PostgreSQL with `docker compose up -d`. "
                "Temporarily falling back to local SQLite: %s",
                exc,
                fallback_url,
            )
            self.active_url = fallback_url
            self.backend_name = "sqlite_fallback"
            return self._create_engine(fallback_url)

    @staticmethod
    def _redact_url(url: str) -> str:
        if "@" in url and "://" in url:
            scheme, rest = url.split("://", 1)
            creds, host = rest.split("@", 1)
            user = creds.split(":", 1)[0]
            return f"{scheme}://{user}:***@{host}"
        return url

    @contextmanager
    def session(self) -> Iterator[Session]:
        db = self.SessionLocal()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def clear_runtime_tables(self) -> None:
        """Reset runtime monitoring tables (invoked by `socctl reset`)."""
        with self.engine.begin() as conn:
            for tbl in reversed(Base.metadata.sorted_tables):
                conn.execute(tbl.delete())

    def close(self) -> None:
        self.engine.dispose()
