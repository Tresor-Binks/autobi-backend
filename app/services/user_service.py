"""
SERVICE UTILISATEUR

Logique métier pour la gestion des utilisateurs.
"""

from sqlalchemy.orm import Session
from datetime import datetime
from typing import Optional
from app.database.models import User, PlanType
from app.core.security import hash_password, verify_password
from app.core.config import settings

# ============================================================================
# CRÉATION D'UTILISATEUR
# ============================================================================

def create_user(
    db: Session,
    email: str,
    password: str,
    first_name: str,
    last_name: str
) -> User:
    """
    Crée un nouvel utilisateur dans la base de données.

    Raises:
        ValueError: Si l'email existe déjà
    """
    existing_user = get_user_by_email(db, email)
    if existing_user:
        raise ValueError("Un utilisateur avec cet email existe déjà")

    password_hash = hash_password(password)

    db_user = User(
        email=email,
        password_hash=password_hash,
        first_name=first_name,
        last_name=last_name,
        plan_type=PlanType.PAY_AS_YOU_GO,
        token_balance=settings.DEFAULT_TOKEN_BALANCE
    )

    db.add(db_user)
    db.commit()
    db.refresh(db_user)

    return db_user


# ============================================================================
# RÉCUPÉRATION D'UTILISATEUR
# ============================================================================

def get_user_by_email(db: Session, email: str) -> Optional[User]:
    """Récupère un utilisateur par son email."""
    return db.query(User).filter(User.email == email).first()


def get_user_by_id(db: Session, user_id: int) -> Optional[User]:
    """Récupère un utilisateur par son ID."""
    return db.query(User).filter(User.id == user_id).first()


# ============================================================================
# AUTHENTIFICATION
# ============================================================================

def authenticate_user(db: Session, email: str, password: str) -> Optional[User]:
    """Authentifie un utilisateur avec email et mot de passe."""
    user = get_user_by_email(db, email)

    if not user:
        return None

    if not verify_password(password, user.password_hash):
        return None

    return user


def update_last_login(db: Session, user: User) -> User:
    """Met à jour la date de dernière connexion."""
    user.last_login = datetime.utcnow()
    db.commit()
    db.refresh(user)

    return user


# ============================================================================
# GESTION DES TOKENS (ATOMIQUE)
# ============================================================================

def deduct_tokens(db: Session, user: User, amount: int, commit: bool = True) -> User:
    """
    Déduit des tokens du solde de l'utilisateur, de façon ATOMIQUE.

    Un seul UPDATE conditionnel (token_balance >= amount) : deux requêtes simultanées
    ne peuvent jamais dépenser deux fois le même solde.
    Ne déduit rien si l'utilisateur possède un forfait mensuel illimité encore valide.

    commit=False : laisse la transaction ouverte (l'appelant commit/rollback lui-même).
    """
    now = datetime.utcnow()

    plan_str = str(user.plan_type.value if hasattr(user.plan_type, "value") else user.plan_type).upper()
    is_monthly = "MONTHLY" in plan_str

    if is_monthly:
        if user.plan_expires_at and user.plan_expires_at > now:
            return user  # Forfait mensuel valide -> aucun token déduit
        raise ValueError("Votre forfait mensuel a expiré")

    if amount <= 0:
        return user

    updated = (
        db.query(User)
        .filter(User.id == user.id, User.token_balance >= amount)
        .update({User.token_balance: User.token_balance - amount}, synchronize_session=False)
    )
    if updated != 1:
        raise ValueError("Solde de tokens insuffisant")

    if commit:
        db.commit()
    db.refresh(user)

    return user


def refund_tokens(db: Session, user_id: int, amount: int, commit: bool = True) -> None:
    """Rembourse des tokens (UPDATE atomique par identifiant)."""
    if amount <= 0:
        return
    db.query(User).filter(User.id == user_id).update(
        {User.token_balance: User.token_balance + amount}, synchronize_session=False
    )
    if commit:
        db.commit()


def add_tokens(db: Session, user: User, amount: int, commit: bool = True) -> User:
    """Ajoute des tokens au solde de l'utilisateur (UPDATE atomique)."""
    refund_tokens(db, user.id, amount, commit=commit)
    if commit:
        db.refresh(user)
    return user


def update_user_profile(db: Session, user: User, first_name: str, last_name: str) -> User:
    """Met à jour le prénom et le nom d'un utilisateur"""
    user.first_name = first_name
    user.last_name = last_name
    db.commit()
    db.refresh(user)
    return user


def change_user_password(db: Session, user: User, current_password: str, new_password: str) -> bool:
    """Vérifie le mot de passe actuel et le remplace par le nouveau"""
    if not verify_password(current_password, user.password_hash):
        return False

    user.password_hash = hash_password(new_password)
    db.commit()
    return True