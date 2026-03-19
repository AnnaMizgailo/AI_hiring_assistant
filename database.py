import datetime
import os
from typing import AsyncGenerator

from sqlalchemy import BigInteger, Boolean, Column, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./hr_assistant.db")

engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

Base = declarative_base()


def utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def _json_default() -> dict:
    return {}


class Job(Base):
    __tablename__ = "jobs"

    id = Column(String, primary_key=True, index=True)
    title = Column(String, nullable=False)
    description = Column(Text, nullable=False)
    threshold_score = Column(Integer, nullable=False)
    requirements_json = Column(JSON, default=_json_default)
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)
    recruiter_id = Column(String, nullable=False)


class Candidate(Base):
    __tablename__ = "candidates"

    id = Column(String, primary_key=True)
    telegram_user_id = Column(BigInteger, unique=True, nullable=False)
    telegram_username = Column(String, nullable=True)
    full_name = Column(String, nullable=True)
    contacts_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=utcnow)


class Application(Base):
    __tablename__ = "applications"

    id = Column(String, primary_key=True)
    job_id = Column(String, ForeignKey("jobs.id"), nullable=False)
    candidate_id = Column(String, ForeignKey("candidates.id"), nullable=False)
    status = Column(String, default="NEW")
    score = Column(Integer, nullable=True)
    score_rationale = Column(Text, nullable=True)
    missing_requirements_json = Column(JSON, nullable=True)
    evidence_snippets_json = Column(JSON, nullable=True)
    screening_answers_json = Column(JSON, default=_json_default)
    screening_summary = Column(Text, nullable=True)
    calendar_event_id = Column(String, nullable=True)
    scheduled_start_dt = Column(DateTime, nullable=True)
    scheduled_end_dt = Column(DateTime, nullable=True)
    feedback_text = Column(Text, nullable=True)
    last_error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class Document(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True)
    candidate_id = Column(String, ForeignKey("candidates.id"), nullable=False)
    file_name = Column(String)
    mime_type = Column(String)
    file_path = Column(String)
    file_hash = Column(String, nullable=True)
    raw_text = Column(Text, nullable=True)
    parse_status = Column(String, default="PENDING")
    last_error = Column(Text, nullable=True)
    parsed_at = Column(DateTime, nullable=True)


class Profile(Base):
    __tablename__ = "profiles"

    candidate_id = Column(String, ForeignKey("candidates.id"), primary_key=True)
    profile_json = Column(JSON)
    confidence_json = Column(JSON)
    missing_fields_json = Column(JSON)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class RecruiterGoogle(Base):
    __tablename__ = "recruiter_google"

    recruiter_id = Column(String, primary_key=True)
    access_token = Column(String, nullable=True)
    refresh_token = Column(String, nullable=True)
    token_expiry = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class Slot(Base):
    __tablename__ = "slots"

    id = Column(String, primary_key=True)
    job_id = Column(String, ForeignKey("jobs.id"), nullable=False)
    recruiter_id = Column(String, nullable=True)
    application_id = Column(String, ForeignKey("applications.id"), nullable=True)
    start_dt = Column(DateTime, nullable=True)
    end_dt = Column(DateTime, nullable=True)
    label = Column(String, nullable=True)
    status = Column(String, default="FREE")
    google_event_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class RagRun(Base):
    __tablename__ = "rag_runs"

    id = Column(String, primary_key=True)
    application_id = Column(String, ForeignKey("applications.id"))
    top_k_chunks_json = Column(JSON)
    prompt_version = Column(String)
    model_version = Column(String)
    created_at = Column(DateTime, default=utcnow)


class Recruiter(Base):
    __tablename__ = "recruiters"

    id = Column(String, primary_key=True)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=True)
    google_id = Column(String, unique=True, nullable=True)
    full_name = Column(String, nullable=True)
    avatar_url = Column(String, nullable=True)
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class ParserFeedback(Base):
    __tablename__ = "parser_feedback"

    id = Column(String, primary_key=True)
    document_id = Column(String, ForeignKey("documents.id"), nullable=False, index=True)
    candidate_id = Column(String, ForeignKey("candidates.id"), nullable=False, index=True)
    recruiter_id = Column(String, nullable=True, index=True)
    approved = Column(Boolean, default=False, nullable=False)
    original_profile_json = Column(JSON, nullable=True)
    corrected_profile_json = Column(JSON, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow)


class ParserTrainingExample(Base):
    __tablename__ = "parser_training_examples"

    id = Column(String, primary_key=True)
    raw_text_hash = Column(String, nullable=False, index=True)
    source = Column(String, nullable=False)  # feedback | manual_import
    document_id = Column(String, ForeignKey("documents.id"), nullable=True)
    candidate_id = Column(String, ForeignKey("candidates.id"), nullable=True)
    reviewer_id = Column(String, nullable=True)
    raw_text = Column(Text, nullable=False)
    target_profile_json = Column(JSON, nullable=False)
    notes = Column(Text, nullable=True)
    quality_score = Column(Float, nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    schema_version = Column(String, default="profile_v2", nullable=False)
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
