#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from parsing import extract_text_details, parse_resume_to_profile


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap parser training dataset from a folder of resumes")
    parser.add_argument("--input-dir", required=True, help="Directory with PDF/DOCX/TXT resumes")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = 0
    skipped = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for path in sorted(input_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            mime_type = {
                ".pdf": "application/pdf",
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ".txt": "text/plain",
            }.get(path.suffix.lower(), "text/plain")
            try:
                ext = extract_text_details(str(path), mime_type)
                profile, _confidence, _missing = parse_resume_to_profile(ext.text)
            except Exception as exc:
                skipped += 1
                print(json.dumps({"skipped": str(path), "reason": str(exc)}, ensure_ascii=False))
                continue
            payload = {
                "source": "bootstrap",
                "raw_text": ext.text,
                "target_profile": profile,
                "notes": f"Auto-bootstrap from {path.name}",
            }
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            records += 1

    print(json.dumps({"written": records, "skipped": skipped, "output": str(output_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
