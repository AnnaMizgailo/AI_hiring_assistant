import asyncio
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from database import Base, Candidate, Document, ParserTrainingExample, Profile
from parser_learning import (
    export_training_examples,
    get_similar_training_examples,
    get_training_stats,
    import_training_examples,
    record_parser_feedback,
)


RAW_TEXT = """
Jane Doe
Senior Python Engineer
Moscow, Russia
jane@example.com | @janedoe

Skills
Python, FastAPI, PostgreSQL, Docker

Experience
Python Engineer @ Rocket Lab
Jan 2022 - Present
Built backend APIs and data services.
"""

BASE_PROFILE = {
    "full_name": "Jane Doe",
    "desired_position": "Senior Python Engineer",
    "location": "Moscow, Russia",
    "skills": ["Python", "FastAPI", "PostgreSQL"],
    "skill_categories": {
        "Python": "technology",
        "FastAPI": "framework",
        "PostgreSQL": "database",
    },
    "spoken_languages": [],
    "experience": [
        {
            "company": "Rocket Lab",
            "position": "Python Engineer",
            "date_start": "2022-01",
            "date_end": None,
            "description": "Built backend APIs and data services.",
        }
    ],
    "education": [],
    "english_level": None,
    "summary": None,
}

CORRECTED_PROFILE = {
    **BASE_PROFILE,
    "skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
    "skill_categories": {
        "Python": "technology",
        "FastAPI": "framework",
        "PostgreSQL": "database",
        "Docker": "tool",
    },
}


async def _make_session(db_path: Path) -> AsyncSession:
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    SessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return SessionLocal()


async def _seed_data(session: AsyncSession) -> None:
    session.add(
        Candidate(
            id="cand-1",
            telegram_user_id=12345,
            telegram_username="janedoe",
            full_name="Jane Doe",
        )
    )
    session.add(
        Document(
            id="doc-1",
            candidate_id="cand-1",
            file_name="resume.txt",
            mime_type="text/plain",
            file_path="/tmp/resume.txt",
            raw_text=RAW_TEXT,
            parse_status="DONE",
        )
    )
    session.add(
        Profile(
            candidate_id="cand-1",
            profile_json=BASE_PROFILE,
            confidence_json={"contacts": {"email": "jane@example.com"}},
            missing_fields_json={"required_for_scoring": [], "empty_fields": []},
        )
    )
    await session.commit()


def test_feedback_creates_training_example_and_similarity_search(tmp_path):
    async def scenario():
        session = await _make_session(tmp_path / "feedback.db")
        try:
            await _seed_data(session)
            result = await record_parser_feedback(
                session,
                document_id="doc-1",
                recruiter_id="recruiter-1",
                approved=True,
                corrected_profile=CORRECTED_PROFILE,
                notes="HR fixed missing Docker skill",
            )
            assert result["training_example_id"]

            examples_result = await session.execute(select(ParserTrainingExample))
            examples = list(examples_result.scalars().all())
            assert len(examples) == 1
            assert examples[0].target_profile_json["skills"] == ["Python", "FastAPI", "PostgreSQL", "Docker"]

            similar = await get_similar_training_examples(session, RAW_TEXT, limit=1)
            assert len(similar) == 1
            assert similar[0]["target_profile"]["skill_categories"]["Docker"] == "tool"

            stats = await get_training_stats(session)
            assert stats["total_examples"] == 1
            assert stats["feedback_count"] == 1
        finally:
            await session.close()

    asyncio.run(scenario())


def test_export_and_import_training_examples(tmp_path):
    async def scenario():
        session = await _make_session(tmp_path / "export.db")
        try:
            await _seed_data(session)
            await record_parser_feedback(
                session,
                document_id="doc-1",
                recruiter_id="recruiter-1",
                approved=True,
                corrected_profile=CORRECTED_PROFILE,
                notes="HR fixed missing Docker skill",
            )
            canonical_path = await export_training_examples(
                session,
                export_format="canonical",
                output_path=str(tmp_path / "canonical.jsonl"),
            )
            sft_path = await export_training_examples(
                session,
                export_format="sft",
                output_path=str(tmp_path / "sft.jsonl"),
            )
        finally:
            await session.close()

        canonical_line = json.loads(Path(canonical_path).read_text(encoding="utf-8").splitlines()[0])
        assert canonical_line["target_profile"]["skill_categories"]["Docker"] == "tool"

        sft_line = json.loads(Path(sft_path).read_text(encoding="utf-8").splitlines()[0])
        assert sft_line["messages"][1]["role"] == "assistant"

        import_session = await _make_session(tmp_path / "import.db")
        try:
            result = await import_training_examples(import_session, canonical_path)
            assert result["imported"] == 1
            stats = await get_training_stats(import_session)
            assert stats["total_examples"] == 1
        finally:
            await import_session.close()

    asyncio.run(scenario())
