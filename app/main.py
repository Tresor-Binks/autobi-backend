from contextlib import asynccontextmanager

import anyio.to_thread
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.routers import auth, analysis, user
from app.database.session import engine, Base

# Cette ligne crée les tables si elles n'existent pas
Base.metadata.create_all(bind=engine)

# Nombre de threads pour les routes synchrones (Pandas, OpenAI, DB)
THREADPOOL_SIZE = 60


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Plus de marge que les 40 threads par défaut (uploads de 3 min possibles)
    anyio.to_thread.current_default_thread_limiter().total_tokens = THREADPOOL_SIZE

    # Maintenance périodique (démarre immédiatement, dans un thread daemon) :
    # - analyses interrompues par un redémarrage → FAILED + remboursement
    # - brouillons jamais payés et abandonnés → supprimés (ligne + fichiers)
    # - fichiers temporaires orphelins
    analysis.start_janitor()

    print(f"🚀 {settings.APP_NAME} v{settings.APP_VERSION} démarré")
    yield
    print(f"🛑 {settings.APP_NAME} arrêté")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Backend API pour l'analyse automatique de fichiers Excel avec IA",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Liste explicite pour éviter tout problème de chargement de config
PROD_ORIGINS = [
    "http://localhost:5173",                            # Dev Web local
    "https://get.autobi.app",
    "tauri://localhost",                                # Tauri (Windows)
    "http://tauri.localhost",                           # Tauri (macOS/Linux)
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=PROD_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Health"])
async def root():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION
    }


# Inclusion des routeurs
app.include_router(auth.router)
app.include_router(analysis.router)
app.include_router(user.router)  # Routeur Utilisateur sous /api/user