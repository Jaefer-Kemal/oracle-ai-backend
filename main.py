import asyncio
import json
import logging
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, text
from sqlalchemy.orm import Session

import config
from auth import (CurrentUser, create_access_token, create_refresh_token, decode_refresh_token,
                  get_current_user, get_optional_user, get_password_hash, require_admin, verify_password)
from models import (AppSettings, ChatHistory, ChatSession, Document, SessionLocal, User, VectorEntry,
                    init_db)
from ratelimit import client_ip, enforce
from services import (AIService, CohereService, ParserService, chat_title, looks_like_greeting,
                      settings)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger("oracle.api")

app = FastAPI(
    title="Oracle AI API",
    description="Answers questions from a company's own documents. Search by Cohere, answers by Google Gemini.",
    version="4.0.0",
)

origins = list(config.ALLOWED_ORIGINS)
if not config.IS_PRODUCTION:
    origins += ["http://localhost:3000", "http://127.0.0.1:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    return response


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    logger.error("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Something went wrong on our side. Please try again."})


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": "Some fields are missing or invalid.", "errors": exc.errors()})


cohere_service: Optional[CohereService] = None
ai_service: Optional[AIService] = None
parser_service = ParserService()
ingestion_lock = threading.Lock()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Schemas ──────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    input: str = Field(..., min_length=1)
    session_id: Optional[str] = None
    is_internal: Optional[bool] = False
    # Accepted for older clients and ignored: history is always read from the server.
    history: Optional[List[Dict[str, str]]] = None


class ManualKnowledgeRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    question: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field(..., min_length=1, max_length=8000)
    category: Optional[str] = Field("Manual entry", max_length=60)


class ConfigUpdate(BaseModel):
    greeting_message: Optional[str] = Field(None, max_length=500)
    fallback_message: Optional[str] = Field(None, max_length=500)
    similarity_threshold: Optional[str] = Field(None, max_length=10)
    suggested_questions: Optional[str] = Field(None, max_length=3000)


class LoginRequest(BaseModel):
    username: str = Field(..., max_length=100)
    password: str = Field(..., max_length=200)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(..., max_length=200)
    new_password: str = Field(..., min_length=10, max_length=200)


class BulkDeleteRequest(BaseModel):
    ids: List[Union[str, int]] = Field(..., max_length=500)


# ── Startup ──────────────────────────────────────────────────────────────────

def purge_old_visitor_chats() -> int:
    """Delete visitor chats past the retention period. Sample (demo) and admin (internal) chats stay."""
    if config.VISITOR_CHAT_RETENTION_DAYS <= 0:
        return 0
    cutoff = datetime.utcnow() - timedelta(days=config.VISITOR_CHAT_RETENTION_DAYS)
    db = SessionLocal()
    try:
        removed = (db.query(ChatSession)
                   .filter(ChatSession.is_demo.isnot(True), ChatSession.is_internal.isnot(True),
                           ChatSession.updated_at < cutoff)
                   .delete(synchronize_session=False))
        db.commit()
        if removed:
            logger.info("Removed %d visitor chats older than %d days.", removed, config.VISITOR_CHAT_RETENTION_DAYS)
        return removed
    finally:
        db.close()


@app.on_event("startup")
def on_startup() -> None:
    global cohere_service, ai_service
    missing = config.check_required()
    if missing:
        message = "Missing or invalid settings: " + ", ".join(missing)
        if config.IS_PRODUCTION:
            raise RuntimeError(message)
        logger.warning(message)
    init_db()
    purge_old_visitor_chats()
    cohere_service = CohereService()
    ai_service = AIService()
    db = SessionLocal()
    try:
        settings.reload(db)
    finally:
        db.close()
    logger.info("Oracle AI API ready. Answer model: %s", config.GOOGLE_MODEL if config.GOOGLE_API_KEY else config.OPENROUTER_MODEL)


# ── Public ───────────────────────────────────────────────────────────────────

@app.get("/", tags=["General"])
def root():
    return {"status": "online", "service": "Oracle AI API"}


@app.get("/health", tags=["General"])
def health(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {"status": "ok"}


@app.get("/config/greeting", tags=["General"])
def get_greeting():
    return {"greeting": settings.get("greeting_message", "Hello!")}


@app.get("/config/suggestions", tags=["General"])
def get_suggestions():
    return {"suggestions": settings.suggestions()}


def _valid_uuid(value: Optional[str]) -> bool:
    try:
        uuid.UUID(str(value))
        return True
    except (ValueError, TypeError):
        return False


def _apply_query_limits(request: Request, user: Optional[CurrentUser]) -> None:
    if user and user.is_admin:
        return
    ip = client_ip(request)
    enforce(f"q:min:{ip}", config.QUERY_LIMIT_PER_MINUTE, 60,
            "You're asking quickly. Please wait a minute and try again.")
    enforce(f"q:day:{ip}", config.QUERY_LIMIT_PER_DAY, 86400,
            "You've reached today's question limit for this demo. Please come back tomorrow.")
    enforce("q:global", config.QUERY_GLOBAL_LIMIT_PER_DAY, 86400,
            "The demo has reached today's limit. Please try again tomorrow.")


def _open_session(db: Session, requested_id: Optional[str], question: str, is_admin: bool, internal: bool):
    """Find or create the chat session. Returns (session id, title, recent history). Runs in a worker thread."""
    session = None
    if _valid_uuid(requested_id):
        session = db.query(ChatSession).filter(ChatSession.id == str(requested_id)).first()
        # Visitors may not write into sample demo conversations or internal admin ones.
        if session and (session.is_demo or (session.is_internal and not is_admin)):
            session = None
    if session is None:
        session = ChatSession(id=str(uuid.uuid4()), title=chat_title(question), is_internal=internal)
        db.add(session)
        db.commit()
    previous = (db.query(ChatHistory).filter(ChatHistory.session_id == session.id)
                .order_by(desc(ChatHistory.timestamp)).limit(6).all())
    history = [{"q": h.query or "", "a": h.answer or ""} for h in reversed(previous)]
    return session.id, session.title, history


def _nearest_chunks(db: Session, query_vector, max_distance: float) -> List[dict]:
    """The 12 closest chunks within the distance limit, as plain dicts. Runs in a worker thread."""
    rows = (db.query(VectorEntry, VectorEntry.embedding.cosine_distance(query_vector).label("dist"))
            .join(Document).filter(Document.is_deleted.is_(False))
            .order_by("dist").limit(12).all())
    return [{"id": r.VectorEntry.id, "doc_id": r.VectorEntry.doc_id, "content": r.VectorEntry.content,
             "filename": r.VectorEntry.document.filename if r.VectorEntry.document else "Unknown",
             "dist": float(r.dist)} for r in rows if r.dist <= max_distance]


def _save_turn(db: Session, session_id: str, question: str, answer: str, sources: List[dict]) -> None:
    db.add(ChatHistory(session_id=session_id, query=question, answer=answer, context_used=sources))
    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if session:
        session.updated_at = datetime.utcnow()
    db.commit()


@app.post("/query", tags=["Query"])
async def query_rag(req: QueryRequest, request: Request, db: Session = Depends(get_db),
                    user: Optional[CurrentUser] = Depends(get_optional_user)):
    started = time.time()
    question = req.input.strip()[: config.MAX_QUESTION_CHARS]
    if not question:
        raise HTTPException(status_code=422, detail="Please type a question.")
    _apply_query_limits(request, user)

    is_admin = bool(user and user.is_admin)
    session_id, session_title, history = await asyncio.to_thread(
        _open_session, db, req.session_id, question, is_admin, bool(req.is_internal and is_admin))

    sources: List[dict] = []
    chunks: List[str] = []
    if not looks_like_greeting(question):
        search_query = await asyncio.to_thread(ai_service.search_query, question, history)
        query_vector = (await asyncio.to_thread(cohere_service.embed, [search_query], "search_query"))[0]
        candidates = await asyncio.to_thread(_nearest_chunks, db, query_vector, settings.threshold())
        ranked = await asyncio.to_thread(cohere_service.rerank, search_query,
                                         [c["content"] for c in candidates], 4)
        if ranked is not None:
            picked = [(candidates[i], score) for i, score in ranked if score >= 0.1]
        else:
            picked = [(c, 1 - c["dist"]) for c in candidates[:4]]
        for row, score in picked:
            chunks.append(row["content"])
            sources.append({
                "id": row["id"],
                "doc_id": row["doc_id"],
                "content": row["content"],
                "score": round(float(score), 3),
                "filename": row["filename"],
            })

    answer, follow_ups, mode = await asyncio.to_thread(ai_service.answer, question, chunks, history)
    await asyncio.to_thread(_save_turn, db, session_id, question, answer, sources)

    return {
        "answer": answer,
        "session_id": session_id,
        "session_title": session_title,
        "sources": sources,
        "mode": mode,
        "follow_ups": follow_ups,
        "latency": round(time.time() - started, 2),
    }


@app.get("/public/sessions/{session_id}/history", tags=["Public"])
def get_public_session_history(session_id: str, db: Session = Depends(get_db)):
    """History of a visitor's own chat. The ID is a random UUID only that visitor knows."""
    if not _valid_uuid(session_id):
        return []
    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if not session:
        return []
    if session.is_internal:
        raise HTTPException(status_code=403, detail="This conversation is private.")
    return (db.query(ChatHistory).filter(ChatHistory.session_id == session_id)
            .order_by(ChatHistory.timestamp).all())


# ── Ingestion (admin only) ───────────────────────────────────────────────────

async def _read_upload(file: UploadFile) -> bytes:
    limit = config.UPLOAD_MAX_MB * 1024 * 1024
    data = bytearray()
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > limit:
            raise HTTPException(status_code=413, detail=f"Files can be up to {config.UPLOAD_MAX_MB} MB.")
    return bytes(data)


def _store_document(db: Session, *, title: str, content_hash: str, category: str, source_type: str,
                    chunks: List[str], metadata: dict) -> int:
    vectors = cohere_service.embed(chunks)
    doc = Document(filename=title, file_hash=content_hash, category=category, source_type=source_type)
    db.add(doc)
    db.flush()
    for chunk, vector in zip(chunks, vectors):
        db.add(VectorEntry(doc_id=doc.id, content=chunk, embedding=vector, metadata_json=metadata))
    db.commit()
    return len(chunks)


@app.post("/ingest", tags=["Ingestion"])
async def ingest_file(file: UploadFile = File(...), category: str = Form("General"),
                      db: Session = Depends(get_db), user: CurrentUser = Depends(require_admin)):
    filename = (file.filename or "upload").replace("\\", "/").split("/")[-1][:200]
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in config.UPLOAD_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Upload a PDF, Word (.docx), .txt or .md file.")
    content = await _read_upload(file)
    if not content:
        raise HTTPException(status_code=400, detail="The file is empty.")

    def work():
        with ingestion_lock:
            content_hash = parser_service.file_hash(content)
            existing = db.query(Document).filter(Document.file_hash == content_hash).first()
            if existing:
                if existing.is_deleted:
                    existing.is_deleted, existing.deleted_at = False, None
                    db.commit()
                    return {"status": "restored", "success": True, "message": "This file was in the trash and has been restored."}
                return {"status": "skipped", "success": False, "chunks": 0, "message": "This file is already in the knowledge base."}
            try:
                raw = parser_service.extract_text(filename, content)
            except Exception:
                raise HTTPException(status_code=400, detail="The file could not be read. Check that it isn't damaged or password-protected.")
            chunks = parser_service.chunk_text(raw)
            if not chunks:
                raise HTTPException(status_code=400, detail="No readable text was found in this file.")
            final_category = (category or "").strip()[:60]
            if not final_category or final_category == "General":
                final_category = ai_service.suggest_category(raw)
            count = _store_document(db, title=filename, content_hash=content_hash, category=final_category,
                                    source_type="file", chunks=chunks, metadata={"category": final_category})
            return {"status": "success", "success": True, "chunks": count,
                    "message": f"Added '{filename}' ({count} sections)."}

    return await asyncio.to_thread(work)


@app.post("/ingest/manual", tags=["Ingestion"])
def ingest_manual(req: ManualKnowledgeRequest, db: Session = Depends(get_db),
                  user: CurrentUser = Depends(require_admin)):
    with ingestion_lock:
        combined = f"Question: {req.question}\nAnswer: {req.answer}"
        content_hash = parser_service.file_hash(combined.encode())
        existing = db.query(Document).filter(Document.file_hash == content_hash).first()
        if existing:
            if existing.is_deleted:
                existing.is_deleted, existing.deleted_at = False, None
                db.commit()
                return {"status": "restored", "success": True, "chunks": 1, "message": "This entry was in the trash and has been restored."}
            return {"status": "skipped", "success": False, "chunks": 0, "message": "An identical entry already exists."}
        _store_document(db, title=req.title, content_hash=content_hash, category=req.category or "Manual entry",
                        source_type="manual", chunks=[combined], metadata={"title": req.title})
        return {"status": "success", "success": True, "chunks": 1, "message": f"Added '{req.title}'."}


@app.post("/ingest/check", tags=["Ingestion"])
def check_similar(req: ManualKnowledgeRequest, db: Session = Depends(get_db),
                  user: CurrentUser = Depends(require_admin)):
    vector = cohere_service.embed([f"Question: {req.question}\nAnswer: {req.answer}"])[0]
    rows = (db.query(VectorEntry, VectorEntry.embedding.cosine_distance(vector).label("dist"))
            .join(Document).filter(Document.is_deleted.is_(False)).order_by("dist").limit(3).all())
    return {"suggestions": [{"content": r.VectorEntry.content, "score": round(1 - r.dist, 3)}
                            for r in rows if r.dist < 0.4]}


# ── Dashboard (viewer = read-only demo) ──────────────────────────────────────

def _sessions_visible_to(user: CurrentUser, db: Session):
    query = db.query(ChatSession)
    if user.is_demo:
        query = query.filter(ChatSession.is_demo.is_(True))
    return query


@app.get("/sessions", tags=["Admin"])
def list_sessions(internal_only: bool = False, scope: Optional[str] = "all", sort: Optional[str] = "newest",
                  search: Optional[str] = None, page: int = 1, page_size: int = 20,
                  db: Session = Depends(get_db), user: CurrentUser = Depends(get_current_user)):
    page, page_size = max(page, 1), min(max(page_size, 1), 100)
    query = _sessions_visible_to(user, db)
    if search:
        term = f"%{search[:100]}%"
        query = query.filter(ChatSession.title.ilike(term) | ChatSession.id.ilike(term))
    if internal_only or scope == "admin":
        query = query.filter(ChatSession.is_internal.is_(True))
    elif scope == "public":
        query = query.filter(ChatSession.is_internal.is_(False))
    query = query.order_by(ChatSession.updated_at if sort == "oldest" else desc(ChatSession.updated_at))
    total = query.count()
    items = query.offset((page - 1) * page_size).limit(page_size).all()
    return {"total": total, "page": page, "page_size": page_size, "items": items}


@app.get("/sessions/{session_id}", tags=["Admin"])
def get_session_history(session_id: str, db: Session = Depends(get_db),
                        user: CurrentUser = Depends(get_current_user)):
    session = _sessions_visible_to(user, db).filter(ChatSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return (db.query(ChatHistory).filter(ChatHistory.session_id == session_id)
            .order_by(ChatHistory.timestamp).all())


@app.get("/admin/dashboard", tags=["Admin"])
def admin_dashboard_stats(db: Session = Depends(get_db), user: CurrentUser = Depends(get_current_user)):
    chats = db.query(ChatHistory).join(ChatSession)
    if user.is_demo:
        chats = chats.filter(ChatSession.is_demo.is_(True))
    return {
        "total_documents": db.query(Document).filter(Document.is_deleted.is_(False)).count(),
        "total_vector_chunks": db.query(VectorEntry).join(Document).filter(Document.is_deleted.is_(False)).count(),
        "total_chats_handled": chats.count(),
    }


def _paged_documents(query, page: int, page_size: int, order):
    page, page_size = max(page, 1), min(max(page_size, 1), 100)
    total = query.count()
    items = query.order_by(order).offset((page - 1) * page_size).limit(page_size).all()
    return {"total": total, "page": page, "page_size": page_size, "items": items}


@app.get("/admin/documents", tags=["Admin"])
def list_documents(category: Optional[str] = None, search: Optional[str] = None,
                   source_type: Optional[str] = None, page: int = 1, page_size: int = 15, db: Session = Depends(get_db),
                   user: CurrentUser = Depends(get_current_user)):
    query = db.query(Document).filter(Document.is_deleted.is_(False))
    if category:
        query = query.filter(Document.category == category)
    if source_type in ("file", "manual"):
        query = query.filter(Document.source_type == source_type)
    if search:
        query = query.filter(Document.filename.ilike(f"%{search[:100]}%"))
    return _paged_documents(query, page, page_size, desc(Document.created_at))


@app.get("/admin/trash", tags=["Admin"])
def list_trash(search: Optional[str] = None, source_type: Optional[str] = None, page: int = 1,
               page_size: int = 15, db: Session = Depends(get_db),
               user: CurrentUser = Depends(get_current_user)):
    query = db.query(Document).filter(Document.is_deleted.is_(True))
    if search:
        query = query.filter(Document.filename.ilike(f"%{search[:100]}%"))
    if source_type:
        query = query.filter(Document.source_type == source_type)
    return _paged_documents(query, page, page_size, desc(Document.deleted_at))


@app.get("/admin/config", tags=["Admin"])
def get_config(db: Session = Depends(get_db), user: CurrentUser = Depends(get_current_user)):
    return {row.key: row.value for row in db.query(AppSettings).all()}


# ── Changes (admin only) ─────────────────────────────────────────────────────

def _get_doc(db: Session, doc_id: int) -> Document:
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@app.post("/admin/restore/{doc_id}", tags=["Admin"])
def restore_doc(doc_id: int, db: Session = Depends(get_db), user: CurrentUser = Depends(require_admin)):
    doc = _get_doc(db, doc_id)
    doc.is_deleted, doc.deleted_at = False, None
    db.commit()
    return {"status": "success"}


@app.delete("/documents/{doc_id}", tags=["Admin"])
def soft_delete_doc(doc_id: int, db: Session = Depends(get_db), user: CurrentUser = Depends(require_admin)):
    doc = _get_doc(db, doc_id)
    doc.is_deleted, doc.deleted_at = True, datetime.utcnow()
    db.commit()
    return {"status": "success"}


@app.delete("/admin/permanent/{doc_id}", tags=["Admin"])
def permanent_delete(doc_id: int, db: Session = Depends(get_db), user: CurrentUser = Depends(require_admin)):
    db.delete(_get_doc(db, doc_id))
    db.commit()
    return {"status": "success"}


@app.post("/documents/bulk-delete", tags=["Admin"])
def bulk_delete_documents(req: BulkDeleteRequest, db: Session = Depends(get_db),
                          user: CurrentUser = Depends(require_admin)):
    ids = [int(i) for i in req.ids if str(i).isdigit()]
    db.query(Document).filter(Document.id.in_(ids)).update(
        {"is_deleted": True, "deleted_at": datetime.utcnow()}, synchronize_session=False)
    db.commit()
    return {"status": "success", "deleted": len(ids)}


@app.delete("/sessions/{session_id}", tags=["Admin"])
def delete_session(session_id: str, db: Session = Depends(get_db), user: CurrentUser = Depends(require_admin)):
    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    db.delete(session)
    db.commit()
    return {"status": "success"}


@app.post("/sessions/bulk-delete", tags=["Admin"])
def bulk_delete_sessions(req: BulkDeleteRequest, db: Session = Depends(get_db),
                         user: CurrentUser = Depends(require_admin)):
    ids = [str(i) for i in req.ids]
    db.query(ChatSession).filter(ChatSession.id.in_(ids)).delete(synchronize_session=False)
    db.commit()
    return {"status": "success", "deleted": len(ids)}


@app.post("/admin/config", tags=["Admin"])
def update_config(req: ConfigUpdate, db: Session = Depends(get_db), user: CurrentUser = Depends(require_admin)):
    updates = req.model_dump(exclude_none=True)
    if "similarity_threshold" in updates:
        try:
            value = float(updates["similarity_threshold"])
        except ValueError:
            raise HTTPException(status_code=422, detail="The match threshold must be a number between 0.05 and 1.")
        if not 0.05 <= value <= 1:
            raise HTTPException(status_code=422, detail="The match threshold must be between 0.05 and 1.")
    if "suggested_questions" in updates:
        try:
            items = json.loads(updates["suggested_questions"])
            assert isinstance(items, list) and all(isinstance(i, str) for i in items)
        except (ValueError, AssertionError):
            raise HTTPException(status_code=422, detail="Suggested questions must be a list of text items.")
    for key, value in updates.items():
        row = db.query(AppSettings).filter(AppSettings.key == key).first()
        if row:
            row.value = str(value)
        else:
            db.add(AppSettings(key=key, value=str(value)))
    db.commit()
    settings.reload(db)
    return {"status": "success"}


# ── Auth ─────────────────────────────────────────────────────────────────────

def _set_refresh_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key="oracle_refresh", value=token, httponly=True, secure=config.COOKIE_SECURE,
        samesite=config.COOKIE_SAMESITE, max_age=60 * 60 * 24 * config.REFRESH_TOKEN_DAYS, path="/auth",
    )


@app.post("/auth/login", tags=["Auth"])
def login(req: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)):
    ip = client_ip(request)
    enforce(f"login:{ip}", config.LOGIN_LIMIT_PER_MINUTE, 60, "Too many sign-in attempts. Wait a minute and try again.")
    enforce(f"login-user:{req.username.lower()}", config.LOGIN_LIMIT_PER_MINUTE * 2, 900,
            "Too many sign-in attempts for this account. Try again in 15 minutes.")
    user = db.query(User).filter(User.username == req.username).first()
    if not user or not verify_password(req.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Wrong username or password.")
    _set_refresh_cookie(response, create_refresh_token(user.username, user.role))
    return {
        "access_token": create_access_token(user.username, user.role),
        "token_type": "bearer",
        "username": user.username,
        "role": user.role,
        "expires_in": config.ACCESS_TOKEN_MINUTES * 60,
    }


@app.post("/auth/demo", tags=["Auth"])
def demo_login(request: Request):
    """Read-only access to the dashboard for portfolio visitors. No refresh token."""
    if not config.DEMO_ENABLED:
        raise HTTPException(status_code=404, detail="The demo is turned off.")
    enforce(f"demo:{client_ip(request)}", 10, 3600, "Too many demo sessions. Try again later.")
    return {
        "access_token": create_access_token("demo", "viewer", config.DEMO_TOKEN_MINUTES),
        "token_type": "bearer",
        "username": "demo",
        "role": "viewer",
        "expires_in": config.DEMO_TOKEN_MINUTES * 60,
    }


@app.post("/auth/refresh", tags=["Auth"])
def refresh(request: Request, response: Response, db: Session = Depends(get_db)):
    payload = decode_refresh_token(request.cookies.get("oracle_refresh", ""))
    if not payload:
        raise HTTPException(status_code=401, detail="Your session has ended. Please sign in again.")
    user = db.query(User).filter(User.username == payload["sub"]).first()
    if not user:
        raise HTTPException(status_code=401, detail="Your session has ended. Please sign in again.")
    _set_refresh_cookie(response, create_refresh_token(user.username, user.role))
    return {"access_token": create_access_token(user.username, user.role),
            "role": user.role, "expires_in": config.ACCESS_TOKEN_MINUTES * 60}


@app.post("/auth/logout", tags=["Auth"])
def logout(response: Response):
    response.delete_cookie("oracle_refresh", path="/auth", secure=config.COOKIE_SECURE,
                           samesite=config.COOKIE_SAMESITE)
    return {"status": "logged out"}


@app.get("/auth/me", tags=["Auth"])
def get_me(user: CurrentUser = Depends(get_current_user)):
    display = "Demo visitor" if user.is_demo else (config.ADMIN_DISPLAY_NAME if user.username == config.ADMIN_USERNAME else user.username)
    return {"username": user.username, "display_name": display, "role": user.role, "read_only": user.is_demo}


@app.post("/auth/change-password", tags=["Auth"])
def change_password(req: PasswordChangeRequest, db: Session = Depends(get_db),
                    user: CurrentUser = Depends(require_admin)):
    record = db.query(User).filter(User.username == user.username).first()
    if not record or not verify_password(req.current_password, record.hashed_password):
        raise HTTPException(status_code=400, detail="Your current password is not correct.")
    record.hashed_password = get_password_hash(req.new_password)
    db.commit()
    return {"status": "success", "message": "Password updated."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
