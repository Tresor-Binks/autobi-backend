"""
SESSION BASE DE DONNÉES

Configuration de la connexion (MySQL) avec SQLAlchemy.
"""

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from app.core.config import settings


# ============================================================================
# CONFIGURATION SQLALCHEMY
# ============================================================================

_db_url = str(settings.DATABASE_URL)

_engine_kwargs = dict(
    pool_pre_ping=True,   # Vérifie la connexion avant utilisation
    echo=settings.DEBUG,  # Log SQL en mode debug
)

if _db_url.startswith("sqlite"):
    # SQLite : pas de pool dimensionnable ; autoriser l'usage multi-threads
    _engine_kwargs["connect_args"] = {"check_same_thread": False}
else:
    # Concurrence : requêtes (pool de threads FastAPI) + workers d'analyse.
    # Total max par processus = pool_size + max_overflow (ici 60).
    # Avec plusieurs workers uvicorn : multiplier, et vérifier max_connections côté MySQL.
    _engine_kwargs.update(
        pool_size=30,
        max_overflow=30,
        pool_timeout=30,
        pool_recycle=1800,  # recycle avant le wait_timeout MySQL
    )

engine = create_engine(settings.DATABASE_URL, **_engine_kwargs)

# Factory de sessions
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Base pour les modèles
Base = declarative_base()


# ============================================================================
# DÉPENDANCE POUR LES ROUTES
# ============================================================================

def get_db():
    """
    Générateur de session de base de données.

    À utiliser comme dépendance dans les routes FastAPI :
    db: Session = Depends(get_db)
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()