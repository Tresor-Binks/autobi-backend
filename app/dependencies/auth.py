"""
DÉPENDANCES D'AUTHENTIFICATION

Fonctions utilisées comme dépendances dans les routes FastAPI.
"""

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from app.database.session import get_db
from app.database.models import User
from app.core.security import decode_access_token
from app.services.user_service import get_user_by_id


# ============================================================================
# SÉCURITÉ HTTP BEARER
# ============================================================================

# Schéma de sécurité pour Swagger UI
security = HTTPBearer()


# ============================================================================
# DÉPENDANCE : UTILISATEUR ACTUEL
# ============================================================================

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
) -> User:
    """
    Récupère l'utilisateur actuellement authentifié à partir du token JWT.

    Fonction synchrone (accès DB bloquant) : FastAPI l'exécute dans son pool de threads.

    Raises:
        HTTPException 401: Si le token est invalide ou expiré
    """
    token = credentials.credentials

    payload = decode_access_token(token)

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token invalide ou expiré",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id: int = payload.get("sub")

    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token invalide",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = get_user_by_id(db, user_id)

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Utilisateur non trouvé",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


# ============================================================================
# DÉPENDANCE : VÉRIFICATION DU PLAN (POUR PLUS TARD)
# ============================================================================

def require_tokens(min_tokens: int):
    """
    Dépendance pour vérifier que l'utilisateur a suffisamment de tokens.

    Usage:
        @router.post("/analyze")
        def analyze(user: User = Depends(require_tokens(10))):
            ...
    """
    def check_tokens(user: User = Depends(get_current_user)) -> User:
        if user.token_balance < min_tokens:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=f"Solde de tokens insuffisant. Minimum requis : {min_tokens}"
            )
        return user

    return check_tokens