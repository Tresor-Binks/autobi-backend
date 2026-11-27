"""
ROUTES D'ANALYSE

Workflow en 2 étapes :
1. POST /analysis/upload
   → Lit le fichier, génère les métadonnées
   → Appelle GPT-4o-mini IMMÉDIATEMENT (timeout 3 min)
   → Crée l'analyse en PENDING, retourne métadonnées + insights

2. POST /analysis/{id}/confirm
   → Verrouille la ligne de l'analyse (anti double-confirm)
   → Vérifie le forfait / débite les jetons de façon atomique
   → Met l'analyse en file d'attente (pool de workers borné)

Autres endpoints :
- POST /analysis/validate          → Validation structure fichier
- POST /analysis/validate-insight  → Validation insight via OpenAI
- GET  /analysis/                  → Liste des analyses
- POST /analysis/{id}/ask          → Question IA sur une analyse
- GET  /analysis/{id}              → Résultats d'une analyse
- DELETE /analysis/{id}            → Suppression

CONCURRENCE
- Routes bloquantes (Pandas, OpenAI, DB) déclarées en `def` : FastAPI les exécute
  dans un pool de threads, la boucle d'événements n'est jamais bloquée.
- Fichiers uniques par upload (user_id + uuid) : aucune collision possible.
- Pool de workers daemon borné (AUTOBI_MAX_CONCURRENT_ANALYSES, défaut 4) + file d'attente.
- Verrou de ligne (SELECT ... FOR UPDATE) sur /confirm + débit de jetons atomique.
- Analyses interrompues (redémarrage) : marquées FAILED et remboursées.
"""

import json
import os
import queue
import threading
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from math import ceil
from pathlib import Path
from typing import Any, List, Optional

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from app.dependencies.auth import get_current_user
from app.database.models import User, Analysis, AnalysisStatus
from app.database.session import get_db, SessionLocal
from app.schemas.analysis import UploadResponse, AnalysisResult, AnalysisListItem
from app.services.analysis_service import run_analysis_pipeline
from app.services.excel_service import SUPPORTED_EXTENSIONS
from app.services.user_service import deduct_tokens, refund_tokens

router = APIRouter(prefix="/analysis", tags=["Analysis"])

TEMP_DIR = Path("data/temp")
UPLOAD_DIR = Path("data/uploads")
RESULTS_DIR = Path("data/results")
TEMP_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = SUPPORTED_EXTENSIONS
MAX_FILE_SIZE = 10 * 1024 * 1024

# ── Réglages de concurrence (surchargeables par variables d'environnement) ──
MAX_CONCURRENT_ANALYSES = int(os.getenv("AUTOBI_MAX_CONCURRENT_ANALYSES", "4"))  # analyses simultanées
MAX_QUEUED_ANALYSES = int(os.getenv("AUTOBI_MAX_QUEUED_ANALYSES", "100"))        # file d'attente max
MAX_ACTIVE_PER_USER = int(os.getenv("AUTOBI_MAX_ACTIVE_PER_USER", "3"))          # analyses simultanées / utilisateur
PROCESSING_TIMEOUT = timedelta(minutes=int(os.getenv("AUTOBI_PROCESSING_TIMEOUT_MIN", "30")))

# Échec du pipeline (OpenAI en erreur, etc.) : rembourser les jetons ?
# False = comportement d'origine (pas de remboursement). Passer à True pour rembourser.
REFUND_ON_FAILURE = False


def calculate_token_cost(file_size_bytes: int) -> int:
    size_ko = file_size_bytes / 1024
    if size_ko <= 10:
        return 1
    return ceil(size_ko / 10)


def _safe_unlink(path: Optional[Path]):
    try:
        if path and path.exists():
            path.unlink()
    except Exception:
        pass


# ============================================================================
# FILE D'ATTENTE + POOL DE WORKERS (threads daemon, bornés)
# ============================================================================

_task_queue: "queue.Queue" = queue.Queue(maxsize=MAX_QUEUED_ANALYSES)
_workers_started = False
_workers_lock = threading.Lock()


def _worker_loop():
    while True:
        kwargs = _task_queue.get()
        try:
            run_analysis_background(**kwargs)
        except Exception:
            traceback.print_exc()
        finally:
            _task_queue.task_done()


def _ensure_workers():
    global _workers_started
    with _workers_lock:
        if _workers_started:
            return
        for i in range(MAX_CONCURRENT_ANALYSES):
            threading.Thread(
                target=_worker_loop, name=f"analysis-worker-{i + 1}", daemon=True
            ).start()
        _workers_started = True
        print(f"🧵 {MAX_CONCURRENT_ANALYSES} worker(s) d'analyse démarré(s)")


def _enqueue(**kwargs):
    """Lève queue.Full si la file est pleine."""
    _ensure_workers()
    _task_queue.put_nowait(kwargs)


# ============================================================================
# ÉCHEC ATOMIQUE + REMBOURSEMENT (jamais deux fois)
# ============================================================================

def _mark_failed(db: Session, analysis_id: int, message: str, refund: bool) -> bool:
    """
    Passe PROCESSING → FAILED de façon atomique (UPDATE conditionnel).
    Rembourse les jetons dans la MÊME transaction, une seule fois.
    Retourne False si l'analyse n'était plus en PROCESSING (déjà terminée / déjà échouée).
    """
    try:
        row = db.query(Analysis.user_id, Analysis.tokens_consumed).filter(
            Analysis.id == analysis_id
        ).first()
        if row is None:
            return False

        amount = int(row.tokens_consumed or 0) if refund else 0
        msg = message[:1800] + (" Jetons remboursés." if amount > 0 else "")
        values = {
            Analysis.status: AnalysisStatus.FAILED,
            Analysis.error_message: msg,
            Analysis.finished_at: datetime.utcnow(),
        }
        if amount > 0:
            values[Analysis.tokens_consumed] = 0

        updated = (
            db.query(Analysis)
            .filter(Analysis.id == analysis_id, Analysis.status == AnalysisStatus.PROCESSING)
            .update(values, synchronize_session=False)
        )
        if updated != 1:
            db.rollback()
            return False

        if amount > 0:
            refund_tokens(db, row.user_id, amount, commit=False)
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise


def _is_stale(analysis: Analysis) -> bool:
    ref = analysis.started_at
    if analysis.status != AnalysisStatus.PROCESSING or ref is None:
        return False
    return datetime.utcnow() - ref > PROCESSING_TIMEOUT


def recover_interrupted_analyses() -> int:
    """
    À appeler au démarrage : les analyses PROCESSING plus anciennes que le timeout
    (thread mort lors d'un redémarrage) passent en FAILED avec remboursement.
    Sûr avec plusieurs workers uvicorn : une analyse récente n'est jamais touchée.
    Les analyses interrompues plus récemment sont rattrapées par GET /analysis/{id}.
    """
    db = SessionLocal()
    count = 0
    try:
        cutoff = datetime.utcnow() - PROCESSING_TIMEOUT
        ids = [
            r.id for r in db.query(Analysis.id).filter(
                Analysis.status == AnalysisStatus.PROCESSING,
                Analysis.started_at < cutoff,
            ).all()
        ]
        db.rollback()
        for aid in ids:
            if _mark_failed(db, aid, "Analyse interrompue (redémarrage du serveur).", refund=True):
                count += 1
        if count:
            print(f"♻️  {count} analyse(s) interrompue(s) récupérée(s) et remboursée(s)")
    except Exception:
        traceback.print_exc()
    finally:
        db.close()
    return count


def cleanup_temp_files(max_age_seconds: int = 3600) -> None:
    """Supprime les fichiers temporaires orphelins (ex. verrou Windows au moment de l'upload)."""
    try:
        now = datetime.now().timestamp()
        for p in TEMP_DIR.iterdir():
            try:
                if p.is_file() and now - p.stat().st_mtime > max_age_seconds:
                    p.unlink()
            except Exception:
                pass
    except Exception:
        pass


# ============================================================================
# CORPS DE REQUÊTES
# ============================================================================

class ConfirmRequest(BaseModel):
    selected_insights: List[Any] = []


class ValidateInsightRequest(BaseModel):
    description: Optional[str] = None
    analysis_id: Optional[int] = None


class AskRequest(BaseModel):
    question: Optional[str] = None


# ============================================================================
# VALIDATE
# ============================================================================

@router.post("/validate")
def validate_file(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    original_name = Path(file.filename or "").name
    ext = Path(original_name).suffix.lower()
    base = {"warnings": [], "sheet_count": 0, "row_count": 0, "column_count": 0,
            "file_name": original_name}

    if ext not in ALLOWED_EXTENSIONS:
        return {"valid": False,
                "errors": [f"Format non supporté : {ext}. Formats acceptés : {', '.join(sorted(ALLOWED_EXTENSIONS))}."],
                "file_size": 0, **base}

    content = file.file.read(MAX_FILE_SIZE + 1)
    if len(content) > MAX_FILE_SIZE:
        return {"valid": False, "errors": ["Fichier trop volumineux. Maximum 10 Mo."],
                "file_size": len(content), **base}

    temp_path = TEMP_DIR / f"validate_{current_user.id}_{uuid.uuid4().hex}{ext}"
    with open(temp_path, "wb") as f_out:
        f_out.write(content)
    try:
        from app.services.excel_service import validate_file_structure
        result = validate_file_structure(str(temp_path))
        return {**result, "file_name": original_name, "file_size": len(content)}
    finally:
        import gc
        gc.collect()
        _safe_unlink(temp_path)


# ============================================================================
# VALIDATE INSIGHT
# ============================================================================

@router.post("/validate-insight")
def validate_custom_insight(
    body: ValidateInsightRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    description = (body.description or "").strip()
    analysis_id = body.analysis_id
    user_id = current_user.id

    if not description or len(description) < 5:
        return {"valid": False, "reason": "Description trop courte.", "error": None}

    columns, column_types = [], {}

    if analysis_id:
        a = db.query(Analysis).filter(Analysis.id == analysis_id, Analysis.user_id == user_id).first()
        if a and a.results:
            meta = a.results.get("metadata", {})
            columns = meta.get("columns", [])
            column_types = {c: i.get("semantic_type", "text") for c, i in meta.get("column_types", {}).items()}

    if not columns:
        latest = db.query(Analysis).filter(
            Analysis.user_id == user_id,
            Analysis.status == AnalysisStatus.COMPLETED
        ).order_by(Analysis.created_at.desc()).first()
        if latest and latest.results:
            meta = latest.results.get("metadata", {})
            columns = meta.get("columns", [])
            column_types = {c: i.get("semantic_type", "text") for c, i in meta.get("column_types", {}).items()}

    if not columns:
        return {"valid": False, "reason": "Impossible de récupérer les colonnes.", "error": None}

    db.rollback()  # libère la connexion pendant l'appel IA

    from app.services.openai_service import validate_custom_insight as ai_validate
    try:
        return ai_validate(description, columns, column_types)
    except Exception as e:
        raise HTTPException(status_code=504, detail=f"Service IA indisponible : {str(e)}")


# ============================================================================
# LISTE DES ANALYSES
# ============================================================================

@router.get("/", response_model=list[AnalysisListItem])
def list_analyses(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    analyses = (
        db.query(Analysis)
        .filter(Analysis.user_id == current_user.id)
        .order_by(Analysis.created_at.desc())
        .all()
    )
    return [
        AnalysisListItem(
            id=a.id, file_name=a.file_name,
            status=a.status.value, tokens_consumed=a.tokens_consumed,
            created_at=a.created_at.isoformat() if a.created_at else None
        )
        for a in analyses
    ]


# ============================================================================
# UPLOAD — ÉTAPE 1/2
# ============================================================================

@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
def upload_file(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    user_id = current_user.id
    original_name = Path(file.filename or "").name
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format non supporté : {ext}. Formats acceptés : {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    content = file.file.read(MAX_FILE_SIZE + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Fichier vide.")
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="Fichier trop volumineux. Maximum 10 Mo.")

    # Libère la connexion DB pendant le traitement long (Pandas + OpenAI jusqu'à 3 min)
    db.rollback()

    # Noms UNIQUES : jamais de collision entre utilisateurs ni entre deux uploads du même fichier
    unique_stem = f"{user_id}_{uuid.uuid4().hex}"
    excel_path = TEMP_DIR / f"{unique_stem}{ext}"   # l'extension est conservée (lecture par format)
    json_path = UPLOAD_DIR / f"{unique_stem}.json"

    with open(excel_path, "wb") as f_out:
        f_out.write(content)

    try:
        from app.services.excel_service import process_uploaded_file, create_sample
        from app.services.openai_service import get_analysis_instructions

        # 1. Lecture + conversion → JSON + métadonnées
        processed = process_uploaded_file(str(excel_path), json_path)
        metadata = processed["metadata"]
        sample = processed.get("sample") or create_sample(processed.get("df"), metadata)

        # 2. Appel OpenAI immédiat (timeout 3 min côté client OpenAI)
        print(f"🤖 Appel GPT-4o-mini pour le fichier {original_name}...")
        try:
            ai_instructions = get_analysis_instructions(sample)
        except Exception as ai_err:
            _safe_unlink(json_path)
            raise HTTPException(
                status_code=504,
                detail=f"L'IA n'a pas répondu dans les 3 minutes. Veuillez réessayer. ({str(ai_err)})"
            )

        suggested_insights = ai_instructions.get("insights", [])
        print(f"✅ {len(suggested_insights)} insights générés par GPT-4o-mini")

        # 3. Création de l'analyse PENDING
        analysis = Analysis(
            user_id=user_id,
            file_name=original_name[:255],
            file_size=len(content),
            file_path=str(json_path),
            status=AnalysisStatus.PENDING,
            tokens_consumed=0,
            results={
                "metadata": metadata,
                "suggested_insights": suggested_insights,
                "ai_instructions": ai_instructions,
            }
        )
        db.add(analysis)
        db.commit()
        db.refresh(analysis)

        print(f"📁 Upload #{analysis.id} prêt ({calculate_token_cost(len(content))} jeton(s) requis)")

        return UploadResponse(
            analysis_id=analysis.id,
            dataset_id=unique_stem,
            file_name=original_name,
            status="pending",
            metadata=metadata,
            suggested_insights=suggested_insights,
            ai_summary=ai_instructions.get("summary", ""),
        )

    except HTTPException:
        raise
    except ValueError as e:
        db.rollback()
        _safe_unlink(json_path)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        db.rollback()
        _safe_unlink(json_path)
        raise HTTPException(status_code=500, detail=f"Erreur conversion : {str(e)}")
    finally:
        import gc
        gc.collect()
        _safe_unlink(excel_path)


# ============================================================================
# CONFIRM — ÉTAPE 2/2
# Verrou de ligne → vérifs → débit atomique → file d'attente.
# ============================================================================

@router.post("/{analysis_id}/confirm")
def confirm_analysis(
    analysis_id: int,
    body: Optional[ConfirmRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    selected_insight_ids: list = body.selected_insights if body else []
    user_id = current_user.id

    if _task_queue.full():
        raise HTTPException(
            status_code=503,
            detail="Le serveur est très sollicité. Réessayez dans quelques minutes (aucun jeton débité)."
        )

    # ── 0. VERROU : un seul /confirm à la fois par analyse ───────────────────
    # Le 2e appel concurrent attend la fin du 1er, puis voit PROCESSING → refusé.
    analysis = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == user_id)
        .populate_existing()
        .with_for_update()
        .first()
    )

    if not analysis:
        raise HTTPException(status_code=404, detail="Analyse introuvable.")

    if analysis.status != AnalysisStatus.PENDING:
        raise HTTPException(
            status_code=400,
            detail="Cette analyse a déjà été lancée ou est terminée."
        )

    user = db.query(User).filter(User.id == user_id).populate_existing().first()
    if not user:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable.")

    active = db.query(func.count(Analysis.id)).filter(
        Analysis.user_id == user_id,
        Analysis.status == AnalysisStatus.PROCESSING,
    ).scalar() or 0
    if active >= MAX_ACTIVE_PER_USER:
        raise HTTPException(
            status_code=429,
            detail=f"Vous avez déjà {active} analyse(s) en cours. Attendez la fin de l'une d'elles."
        )

    # ── 1. VÉRIFICATION DU TYPE DE PLAN ──────────────────────────────────────
    now = datetime.now(timezone.utc)

    plan_val = user.plan_type.value if hasattr(user.plan_type, "value") else str(user.plan_type or "")
    is_monthly = "MONTHLY" in str(plan_val).upper()

    if is_monthly:
        expires_at = user.plan_expires_at
        if expires_at:
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            if expires_at < now:
                raise HTTPException(
                    status_code=403,
                    detail="Votre abonnement mensuel a expiré. Veuillez le renouveler."
                )
        token_cost = 0  # AUCUN JETON DÉDUIT POUR LE FORFAIT MENSUEL
    else:
        token_cost = calculate_token_cost(analysis.file_size or 0)
        if user.token_balance < token_cost:
            raise HTTPException(
                status_code=402,
                detail=f"Solde insuffisant. Requis : {token_cost} jeton(s), disponible : {user.token_balance}."
            )

    # ── 2. PRÉPARATION ───────────────────────────────────────────────────────
    existing_results = dict(analysis.results or {})
    ai_instructions = existing_results.get("ai_instructions", {})
    all_suggested = existing_results.get("suggested_insights", [])
    metadata = existing_results.get("metadata", {})

    if selected_insight_ids:
        selected_insights = [ins for ins in all_suggested if ins.get("id") in selected_insight_ids]
    else:
        selected_insights = all_suggested

    # Fichier présent AVANT tout débit
    json_path = Path(analysis.file_path) if analysis.file_path else None
    if not json_path or not json_path.exists():
        analysis.status = AnalysisStatus.FAILED
        analysis.error_message = "Fichier de données introuvable."
        analysis.finished_at = datetime.utcnow()
        db.commit()
        raise HTTPException(status_code=500, detail="Fichier de données introuvable.")

    # ── 3. DÉBIT ATOMIQUE + PASSAGE EN PROCESSING (une seule transaction) ────
    if token_cost > 0:
        try:
            deduct_tokens(db, user, token_cost, commit=False)
        except ValueError:
            db.rollback()
            raise HTTPException(status_code=402, detail="Solde de jetons insuffisant.")
        print(f"💰 {token_cost} jeton(s) déduit(s) pour user#{user_id}")

    analysis.status = AnalysisStatus.PROCESSING
    analysis.tokens_consumed = token_cost
    analysis.started_at = datetime.utcnow()   # = mise en file ; sert aussi au contrôle de péremption
    analysis.finished_at = None
    analysis.error_message = None
    existing_results["selected_insights"] = selected_insights
    analysis.results = existing_results
    flag_modified(analysis, "results")
    db.commit()

    # ── 4. MISE EN FILE D'ATTENTE (workers bornés) ───────────────────────────
    try:
        _enqueue(
            analysis_id=analysis_id,
            json_path=str(json_path),
            metadata=metadata,
            ai_instructions=ai_instructions,
            selected_insights=selected_insights,
        )
    except queue.Full:
        _mark_failed(db, analysis_id, "Serveur très sollicité : analyse non démarrée.", refund=True)
        raise HTTPException(
            status_code=503,
            detail="Le serveur est très sollicité. Réessayez dans quelques minutes (jetons remboursés)."
        )

    print(f"🚀 Analyse #{analysis_id} en file — {len(selected_insights)} insight(s) sélectionné(s)")

    db.refresh(user)
    return {
        "analysis_id": analysis_id,
        "status": "processing",
        "tokens_consumed": token_cost,
        "tokens_remaining": user.token_balance,
        "selected_insights_count": len(selected_insights),
    }


# ============================================================================
# TÂCHE DE FOND (exécutée par un worker du pool)
# ============================================================================

def run_analysis_background(
    analysis_id: int,
    json_path: str,
    metadata: dict,
    ai_instructions: dict,
    selected_insights: list,
):
    print(f"🔄 Background #{analysis_id}")

    db = SessionLocal()  # session indépendante pour ce thread
    try:
        analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
        if not analysis:
            print(f"❌ Background #{analysis_id}: analyse supprimée")
            return
        if analysis.status != AnalysisStatus.PROCESSING:
            print(f"⏭️  Background #{analysis_id}: statut {analysis.status.value}, ignorée")
            return
        db.rollback()  # libère la connexion pendant le calcul + l'appel OpenAI

        dataset_stem = Path(json_path).stem
        results = run_analysis_pipeline(
            dataset_id=dataset_stem,
            sample=None,
            metadata=metadata,
            ai_instructions=ai_instructions,
            selected_insights=selected_insights,
            json_path=json_path,
        )

        # Sauvegarde fichier (écriture atomique ; nom unique donc sans collision)
        try:
            results_path = RESULTS_DIR / f"{dataset_stem}_results.json"
            tmp_path = results_path.with_suffix(".tmp")
            snapshot = dict(results)
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, ensure_ascii=False, indent=2, default=str)
            os.replace(tmp_path, results_path)
        except Exception as save_err:
            print(f"⚠️ Sauvegarde fichier ignorée : {save_err}")

        # Écriture finale sous verrou : seulement si l'analyse est toujours PROCESSING
        analysis = (
            db.query(Analysis).filter(Analysis.id == analysis_id)
            .populate_existing().with_for_update().first()
        )
        if not analysis or analysis.status != AnalysisStatus.PROCESSING:
            db.rollback()
            print(f"⏭️  Résultat #{analysis_id} écarté (analyse supprimée ou déjà clôturée)")
            return

        existing = dict(analysis.results or {})
        existing.update(results)
        analysis.results = existing
        flag_modified(analysis, "results")
        analysis.status = AnalysisStatus.COMPLETED
        analysis.finished_at = datetime.utcnow()
        db.commit()
        print(f"✅ Analyse #{analysis_id} terminée — {len(existing.get('charts') or [])} graphiques, "
              f"{len(existing.get('kpis') or [])} KPIs")

    except Exception as e:
        print(f"❌ Erreur #{analysis_id}: {e}")
        traceback.print_exc()
        try:
            db.rollback()
            _mark_failed(db, analysis_id, str(e), refund=REFUND_ON_FAILURE)
        except Exception:
            traceback.print_exc()
    finally:
        db.close()


# ============================================================================
# QUESTION IA
# ============================================================================

@router.post("/{analysis_id}/ask")
def ask_question(
    analysis_id: int,
    body: AskRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    question = (body.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question vide.")

    analysis = db.query(Analysis).filter(
        Analysis.id == analysis_id,
        Analysis.user_id == current_user.id
    ).first()

    if not analysis:
        raise HTTPException(status_code=404, detail="Analyse introuvable.")
    if analysis.status != AnalysisStatus.COMPLETED:
        raise HTTPException(status_code=400, detail="L'analyse n'est pas encore terminée.")

    results = analysis.results or {}
    metadata = results.get("metadata", {})
    ai_instructions = results.get("ai_instructions", {})
    insights = results.get("insights", [])
    file_name = analysis.file_name
    db.rollback()  # libère la connexion pendant l'appel IA

    context = f"""Tu es un assistant expert en analyse de données.
Fichier : {file_name}
Lignes : {metadata.get('row_count', 'N/A')} | Colonnes : {metadata.get('columns', [])}
Numériques : {metadata.get('numeric_columns', [])} | Catégorielles : {metadata.get('categorical_columns', [])}
Résumé : {ai_instructions.get('summary', 'Non disponible')}
Insights : {chr(10).join([f"- {i.get('title','')}: {i.get('value','')}" for i in insights[:5]])}
Réponds en français, de manière claire et concise."""

    try:
        from app.services.openai_service import get_openai_client
        client = get_openai_client()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": context}, {"role": "user", "content": question}],
            temperature=0.3, max_tokens=800,
        )
        return {"answer": response.choices[0].message.content.strip(), "service_unavailable": False}

    except Exception as e:
        msg = str(e).lower()
        if "quota" in msg or "429" in msg:
            detail = "Quota OpenAI épuisé."
        elif "api_key" in msg or "authentication" in msg:
            detail = "Service IA indisponible."
        elif "connection" in msg:
            detail = "Impossible de contacter le service IA."
        else:
            detail = "Service IA temporairement indisponible."
        return {"answer": None, "service_unavailable": True, "detail": detail}


# ============================================================================
# GET ANALYSE
# ============================================================================

@router.get("/{analysis_id}", response_model=AnalysisResult)
def get_analysis(
    analysis_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analyse introuvable")
    if analysis.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Accès refusé")

    # Analyse bloquée (serveur redémarré pendant le traitement) → FAILED + remboursement
    if _is_stale(analysis):
        _mark_failed(db, analysis.id, "Analyse interrompue (délai dépassé).", refund=True)
        db.refresh(analysis)

    results = analysis.results or {}
    return AnalysisResult(
        analysis_id=analysis.id,
        dataset_id=Path(analysis.file_path).stem if analysis.file_path else "",
        file_name=analysis.file_name,
        status=analysis.status.value,
        metadata=results.get("metadata"),
        summary=results.get("summary"),
        kpis=results.get("kpis"),
        charts=results.get("charts"),
        insights=results.get("insights"),
        explanations=results.get("explanations"),
        ai_instructions=results.get("ai_instructions"),
        suggested_insights=results.get("suggested_insights"),
        tokens_consumed=analysis.tokens_consumed,
        created_at=analysis.created_at.isoformat() if analysis.created_at else None
    )


# ============================================================================
# DELETE ANALYSE
# ============================================================================

@router.delete("/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_analysis(
    analysis_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analyse introuvable")
    if analysis.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Accès refusé")

    if analysis.status == AnalysisStatus.PROCESSING and not _is_stale(analysis):
        raise HTTPException(
            status_code=409,
            detail="Analyse en cours de traitement : suppression impossible pour l'instant."
        )

    if analysis.file_path:
        p = Path(analysis.file_path)
        _safe_unlink(p)
        _safe_unlink(RESULTS_DIR / f"{p.stem}_results.json")

    db.delete(analysis)
    db.commit()