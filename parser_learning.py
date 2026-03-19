from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from database import Candidate, Document, ParserFeedback, ParserTrainingExample, Profile


def _normalize_whitespace(text: str) -> str:
    return " ".join((text or "").split()).strip()


def _profile_schema_version(profile: Dict[str, Any]) -> str:
    if isinstance(profile, dict) and isinstance(profile.get("schema_version"), str) and profile.get("schema_version"):
        return profile["schema_version"]
    return "profile_v2"


def _canonicalize_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    from parsing import canonicalize_profile_payload

    return canonicalize_profile_payload(profile or {})


def _hash_raw_text(text: str) -> str:
    return hashlib.sha256(_normalize_whitespace(text).encode("utf-8")).hexdigest()


def _profile_to_target_json(profile: Dict[str, Any]) -> str:
    return json.dumps(_canonicalize_profile(profile), ensure_ascii=False, sort_keys=True)


def _profile_to_sft_messages(raw_text: str, target_profile: Dict[str, Any]) -> Dict[str, Any]:
    from parsing import build_parsing_prompt

    target = _canonicalize_profile(target_profile)
    prompt = build_parsing_prompt(raw_text, few_shot_examples=[])
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ]
    }


async def get_similar_training_examples(db: AsyncSession, raw_text: str, limit: int = 3) -> List[Dict[str, Any]]:
    raw_text = _normalize_whitespace(raw_text)
    if not raw_text:
        return []

    result = await db.execute(
        select(ParserTrainingExample)
        .where(ParserTrainingExample.is_active.is_(True))
        .order_by(ParserTrainingExample.updated_at.desc())
        .limit(200)
    )
    rows = list(result.scalars().all())
    if not rows:
        return []

    corpus = [_normalize_whitespace(row.raw_text) for row in rows]
    if not any(corpus):
        return []

    vectorizer = TfidfVectorizer(max_features=4000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus + [raw_text])
    query_vec = matrix[-1]
    scores = cosine_similarity(query_vec, matrix[:-1]).ravel()

    ranked_indices = sorted(range(len(rows)), key=lambda idx: float(scores[idx]), reverse=True)
    selected: List[Dict[str, Any]] = []
    for idx in ranked_indices[:limit]:
        row = rows[idx]
        selected.append(
            {
                "id": row.id,
                "raw_text": row.raw_text,
                "target_profile": row.target_profile_json,
                "quality_score": row.quality_score,
                "source": row.source,
                "score": float(scores[idx]),
            }
        )
    return selected


async def _upsert_training_example(
    db: AsyncSession,
    *,
    raw_text: str,
    target_profile: Dict[str, Any],
    source: str,
    document_id: Optional[str] = None,
    candidate_id: Optional[str] = None,
    reviewer_id: Optional[str] = None,
    notes: Optional[str] = None,
    quality_score: Optional[float] = None,
    is_active: bool = True,
) -> ParserTrainingExample:
    raw_text = _normalize_whitespace(raw_text)
    canonical_profile = _canonicalize_profile(target_profile)
    raw_hash = _hash_raw_text(raw_text)

    existing_result = await db.execute(
        select(ParserTrainingExample)
        .where(ParserTrainingExample.raw_text_hash == raw_hash)
        .order_by(ParserTrainingExample.updated_at.desc())
        .limit(1)
    )
    example = existing_result.scalar_one_or_none()

    if example is None:
        example = ParserTrainingExample(
            id=str(uuid.uuid4()),
            raw_text_hash=raw_hash,
            raw_text=raw_text,
            target_profile_json=canonical_profile,
            source=source,
            document_id=document_id,
            candidate_id=candidate_id,
            reviewer_id=reviewer_id,
            notes=notes,
            quality_score=quality_score,
            is_active=is_active,
            schema_version=_profile_schema_version(canonical_profile),
        )
        db.add(example)
    else:
        example.raw_text = raw_text
        example.target_profile_json = canonical_profile
        example.source = source
        example.document_id = document_id or example.document_id
        example.candidate_id = candidate_id or example.candidate_id
        example.reviewer_id = reviewer_id or example.reviewer_id
        example.notes = notes or example.notes
        example.quality_score = quality_score if quality_score is not None else example.quality_score
        example.is_active = is_active
        example.schema_version = _profile_schema_version(canonical_profile)
    await db.flush()
    return example


async def record_parser_feedback(
    db: AsyncSession,
    *,
    document_id: str,
    recruiter_id: Optional[str],
    approved: bool,
    corrected_profile: Optional[Dict[str, Any]] = None,
    notes: Optional[str] = None,
    create_training_example: bool = True,
) -> Dict[str, Any]:
    doc_result = await db.execute(select(Document).where(Document.id == document_id))
    doc = doc_result.scalar_one_or_none()
    if doc is None:
        raise ValueError("document not found")

    profile_result = await db.execute(select(Profile).where(Profile.candidate_id == doc.candidate_id))
    profile_row = profile_result.scalar_one_or_none()
    current_profile = profile_row.profile_json if profile_row and isinstance(profile_row.profile_json, dict) else {}
    original_profile = _canonicalize_profile(current_profile)
    final_profile = _canonicalize_profile(corrected_profile or original_profile)

    feedback = ParserFeedback(
        id=str(uuid.uuid4()),
        document_id=doc.id,
        candidate_id=doc.candidate_id,
        recruiter_id=recruiter_id,
        approved=approved,
        original_profile_json=original_profile,
        corrected_profile_json=final_profile,
        notes=notes,
    )
    db.add(feedback)

    if corrected_profile and profile_row is not None:
        profile_row.profile_json = final_profile
        missing_fields = profile_row.missing_fields_json or {}
        confidence_json = profile_row.confidence_json or {}
        if isinstance(confidence_json, dict):
            extraction = confidence_json.get("extraction") or {}
            if isinstance(extraction, dict):
                extraction["last_feedback_applied"] = True
                confidence_json["extraction"] = extraction
            profile_row.confidence_json = confidence_json
        if isinstance(missing_fields, dict):
            empty_fields = [key for key, value in final_profile.items() if value in (None, [], {}, "") and key != "skill_categories"]
            missing_fields["empty_fields"] = empty_fields
            missing_fields["required_for_scoring"] = [key for key in ("skills", "experience") if final_profile.get(key) in (None, [], {}, "")]
            profile_row.missing_fields_json = missing_fields

        candidate_result = await db.execute(select(Candidate).where(Candidate.id == doc.candidate_id))
        candidate = candidate_result.scalar_one_or_none()
        if candidate and final_profile.get("full_name"):
            candidate.full_name = final_profile.get("full_name")

    training_example = None
    if create_training_example and doc.raw_text:
        quality_score = 1.0 if approved else 0.9 if corrected_profile else 0.75
        training_example = await _upsert_training_example(
            db,
            raw_text=doc.raw_text,
            target_profile=final_profile,
            source="feedback",
            document_id=doc.id,
            candidate_id=doc.candidate_id,
            reviewer_id=recruiter_id,
            notes=notes,
            quality_score=quality_score,
            is_active=True,
        )

    await db.commit()
    return {
        "feedback_id": feedback.id,
        "document_id": document_id,
        "approved": approved,
        "training_example_id": training_example.id if training_example else None,
    }


async def import_training_examples(db: AsyncSession, file_path: str, source: str = "manual_import") -> Dict[str, Any]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(file_path)

    imported = 0
    skipped = 0
    example_ids: List[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            skipped += 1
            continue

        raw_text = payload.get("raw_text")
        target_profile = payload.get("target_profile") or payload.get("profile")
        notes = payload.get("notes")
        quality_score = payload.get("quality_score")

        if not raw_text or not isinstance(target_profile, dict):
            skipped += 1
            continue

        example = await _upsert_training_example(
            db,
            raw_text=raw_text,
            target_profile=target_profile,
            source=payload.get("source") or source,
            document_id=payload.get("document_id"),
            candidate_id=payload.get("candidate_id"),
            reviewer_id=payload.get("reviewer_id"),
            notes=notes,
            quality_score=float(quality_score) if quality_score is not None else None,
            is_active=bool(payload.get("is_active", True)),
        )
        example_ids.append(example.id)
        imported += 1

    await db.commit()
    return {"imported": imported, "skipped": skipped, "example_ids": example_ids}


async def export_training_examples(
    db: AsyncSession,
    *,
    export_format: str = "canonical",
    only_active: bool = True,
    output_path: Optional[str] = None,
) -> str:
    query = select(ParserTrainingExample).order_by(ParserTrainingExample.updated_at.desc())
    if only_active:
        query = query.where(ParserTrainingExample.is_active.is_(True))
    result = await db.execute(query)
    rows = list(result.scalars().all())

    if output_path is None:
        suffix = ".jsonl"
        fd, temp_path = tempfile.mkstemp(prefix=f"parser_training_{export_format}_", suffix=suffix)
        Path(temp_path).unlink(missing_ok=True)
        output_path = temp_path

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            payload = {
                "id": row.id,
                "raw_text": row.raw_text,
                "target_profile": _canonicalize_profile(row.target_profile_json or {}),
                "source": row.source,
                "document_id": row.document_id,
                "candidate_id": row.candidate_id,
                "reviewer_id": row.reviewer_id,
                "notes": row.notes,
                "quality_score": row.quality_score,
                "schema_version": row.schema_version,
            }
            if export_format == "sft":
                payload = _profile_to_sft_messages(row.raw_text, payload["target_profile"])
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    return str(out_path)


async def get_training_stats(db: AsyncSession) -> Dict[str, Any]:
    total_examples = await db.scalar(select(func.count()).select_from(ParserTrainingExample))
    active_examples = await db.scalar(
        select(func.count()).select_from(ParserTrainingExample).where(ParserTrainingExample.is_active.is_(True))
    )
    feedback_count = await db.scalar(select(func.count()).select_from(ParserFeedback))

    last_feedback_result = await db.execute(
        select(ParserFeedback).order_by(ParserFeedback.created_at.desc()).limit(1)
    )
    last_feedback = last_feedback_result.scalar_one_or_none()

    return {
        "total_examples": int(total_examples or 0),
        "active_examples": int(active_examples or 0),
        "feedback_count": int(feedback_count or 0),
        "last_feedback_at": last_feedback.created_at.isoformat() + "Z" if last_feedback else None,
    }
