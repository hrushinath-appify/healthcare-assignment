"""
Database configuration and session management for Healthcare Chat API
"""

from sqlalchemy import create_engine, MetaData
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from contextlib import asynccontextmanager
from typing import AsyncGenerator
import asyncio

from ..config import settings

# Create sync engine
engine = create_engine(
    settings.database_url,
    echo=settings.database_echo,
    pool_pre_ping=True,
    connect_args={"check_same_thread": False} if "sqlite" in settings.database_url else {}
)

# Create async engine for async operations
async_database_url = settings.database_url
if async_database_url.startswith("sqlite"):
    async_database_url = async_database_url.replace("sqlite:///", "sqlite+aiosqlite:///")
elif async_database_url.startswith("postgresql"):
    async_database_url = async_database_url.replace("postgresql://", "postgresql+asyncpg://")

try:
    async_engine = create_async_engine(
        async_database_url,
        echo=settings.database_echo,
        pool_pre_ping=True
    )
except Exception as e:
    # Fallback to sync for compatibility
    async_engine = None
    print(f"Async engine initialization failed, using sync: {e}")

# Session factories
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

if async_engine:
    AsyncSessionLocal = async_sessionmaker(
        async_engine, 
        class_=AsyncSession,
        expire_on_commit=False
    )
else:
    AsyncSessionLocal = None

# Base class for models
Base = declarative_base()

# Metadata for migrations
metadata = MetaData()


def get_db() -> Session:
    """
    Dependency to get database session
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@asynccontextmanager
async def get_async_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Async context manager to get async database session
    """
    if AsyncSessionLocal is None:
        raise RuntimeError("Async database not configured")
    
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


def create_tables():
    """
    Create all database tables
    """
    Base.metadata.create_all(bind=engine)


async def create_tables_async():
    """
    Create all database tables asynchronously
    """
    if async_engine:
        async with async_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)


def drop_tables():
    """
    Drop all database tables (use with caution!)
    """
    Base.metadata.drop_all(bind=engine)


async def close_db_connections():
    """
    Close database connections
    """
    if async_engine:
        await async_engine.dispose()
    engine.dispose()