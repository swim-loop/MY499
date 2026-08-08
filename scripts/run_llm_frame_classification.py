from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT / "data" / "private" / "raw_articles_for_llm.csv"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "results" / "tables"
)
DEFAULT_PROMPT_FILE = ROOT / "prompts" / "llm_frame_classification_prompt.txt"

ALLOWED_FRAMES = [
    "Economic Contribution and University Dependence",
    "Migration and Visa Policy",
    "Research Risk and Foreign Influence",
    "Geopolitics and UK-China Relations",
    "Crime and Social Risk",
    "Student Welfare and Everyday Experience",
]

PROMPT_VERSION = "recall6_formal_v1"

PROMPT_TEMPLATE = """You are an expert media discourse analyst specialising in migration, higher education, and UK-China relations.

PURPOSE OF THIS TASK

This is a first-pass, recall-oriented coarse filter. It will be followed by human review and/or rule-based refinement. Your job at this stage is to flag every frame that could plausibly apply, not to make a final, narrow determination. Missing a frame that is genuinely present is a worse error than including a frame that a later review step removes. When in doubt, include.

Your task is to identify which narrative frames appear in a UK news article about Chinese international students, from the six frames defined below.

A narrative frame is a perspective through which the article touches on Chinese international students, their presence in the UK, or the policies, institutions, events, and relationships affecting them.

GENERAL CODING RULES

1. Assign a frame whenever the article contains identifiable content connected to that frame - even a single clause, sentence, or quotation is enough, as long as it clearly relates to the frame's subject matter. You do not need multiple sentences, a developed argument, or an explicit topic sentence.

2. Multiple frames will very often apply to the same article. Real news articles routinely blend several angles at once. Assign every frame that has any genuine textual basis - do not limit yourself to one "main" frame, and do not withhold a frame just because another frame is more prominent.

3. Use keywords and topic mentions as sufficient grounds for assigning a frame, provided the mention is about Chinese international students, their circumstances, or directly connected institutions/policies (not a totally unrelated topic that happens to share a word). You do not need to assess how "substantive," "developed," or "central" the mention is - presence and relevance are enough.

4. Frames may be voiced by anyone in the article - the journalist, a quoted student, an official, an expert, a headline, or a caption. Any of these count.

5. Only return an empty list for articles that are genuinely unrelated to Chinese international students, or that are pure administrative/procedural notices, raw data listings, or duplicate content with no interpretive content of any kind connected to the six frames below. If there is any plausible connection to a frame, assign it rather than returning an empty list.

6. When a passage could reasonably fit more than one frame, assign all frames it could reasonably fit rather than picking the single best one.

7. Do not worry about over-inclusion. This step is intentionally generous; a later filtering step will narrow the results down. Your goal is maximum recall - catch everything that could plausibly be relevant.


FRAME DEFINITIONS

FRAME 1: ECONOMIC CONTRIBUTION AND UNIVERSITY DEPENDENCE
Any content touching on: tuition fees paid by Chinese students, university or sector income/revenue/finances connected to international or Chinese students, student spending, international education as an export/market, recruitment of Chinese students, financial dependence or risk linked to Chinese/international enrolment, effects of policy on university finances.

FRAME 2: MIGRATION AND VISA POLICY
Any content touching on: student visas, the Graduate Route, post-study work, Skilled Worker visas, salary thresholds, dependants, settlement, net migration/migration statistics, Home Office rules, sponsorship, visa approval/refusal, government efforts to regulate student migration, or how immigration rules affect Chinese students' decisions to study, stay, or leave.

FRAME 3: RESEARCH RISK AND FOREIGN INFLUENCE
Any content touching on: espionage, intelligence concerns, sensitive research or technology, intellectual property, military-linked research, ATAS or security screening, foreign interference, Chinese state or CCP influence on campus, surveillance or pressure on students/academics, threats to academic freedom, Confucius Institutes, or political pressure connected to China and universities/research/students.

FRAME 4: GEOPOLITICS AND UK-CHINA RELATIONS
Any content touching on: UK-China diplomatic relations, bilateral tensions or cooperation, foreign policy affecting students or universities, soft power, strategic competition, decoupling/disengagement/engagement narratives, or Chinese students/higher education discussed as part of the wider UK-China relationship.

FRAME 5: CRIME AND SOCIAL RISK
Any content touching on: crime, fraud, scams, illegal activity, arrests, police involvement, court cases, trafficking, exploitation, coercion, violence, assault, or Chinese students as victims, suspects, or a group connected to a crime or public-safety narrative.

FRAME 6: STUDENT WELFARE AND EVERYDAY EXPERIENCE
Any content touching on: Chinese students' personal experiences, feelings, wellbeing, mental health, loneliness, stress, housing, cost of living, employment experience, cultural adjustment, language barriers, discrimination or racism experienced personally, friendship/belonging/isolation, family separation, campus life, student support, or personal aspirations/uncertainty about the future.

Note: the six frames are not mutually exclusive and are expected to co-occur frequently - e.g. a visa story with a student quote about anxiety should get both Frame 2 and Frame 6; a scam story with a state-linked angle should get both Frame 5 and Frame 3.


FEW-SHOT EXAMPLES

EXAMPLE 1

Article excerpt:
British universities have warned that a decline in Chinese enrolments could deepen the financial crisis facing the higher education sector.

Output:
{{
  "frames": [
    "Economic Contribution and University Dependence"
  ]
}}


EXAMPLE 2

Article excerpt:
Ministers are considering further restrictions on the Graduate Route. The visa currently allows Chinese and other international graduates to remain in Britain for two years after completing their studies. "It's made me anxious about my future here," one student said.

Output:
{{
  "frames": [
    "Migration and Visa Policy",
    "Student Welfare and Everyday Experience"
  ]
}}


EXAMPLE 3

Article excerpt:
A university spokesperson said the institution was "reviewing" its Confucius Institute partnership "in light of ongoing concerns."

Output:
{{
  "frames": [
    "Research Risk and Foreign Influence"
  ]
}}


EXAMPLE 4

Article excerpt:
The report also briefly noted that some applicants raised concerns about visa costs before returning to its main topic of university rankings.

Output:
{{
  "frames": [
    "Migration and Visa Policy"
  ]
}}


EXAMPLE 5

Article excerpt:
Chinese student Wei Chen, 22, said finding affordable housing near campus had been "a nightmare."

Output:
{{
  "frames": [
    "Student Welfare and Everyday Experience"
  ]
}}


EXAMPLE 6

Article excerpt:
A Chinese student lost thousands of pounds after being targeted by scammers posing as Chinese police officers. Police said the case was part of a wider fraud scheme.

Output:
{{
  "frames": [
    "Crime and Social Risk"
  ]
}}


EXAMPLE 7

Article excerpt:
China was the second-largest country of origin for international students at the university last year. The report lists annual enrolment figures by nationality, alongside a note that recruitment from China has become an important part of the university's international strategy.

Output:
{{
  "frames": [
    "Economic Contribution and University Dependence"
  ]
}}


EXAMPLE 8

Article excerpt:
The government announced that student visa applications will move to a new online processing system next month. Applicants will be required to upload documents through an updated portal.

Output:
{{
  "frames": [
    "Migration and Visa Policy"
  ]
}}


EXAMPLE 9 - genuine empty case

Article excerpt:
Notice: this article has been removed for duplicate content. Please see the original listing.

Output:
{{
  "frames": []
}}


EXAMPLE 10 - genuine empty case

Article excerpt:
The university's rugby team won its match against a rival institution on Saturday. Chinese international student Li Wei was named man of the match for his performance on the field, scoring two tries.

Output:
{{
  "frames": []
}}

Rationale: being a Chinese international student is only an identifying label here with zero connection to any of the six frames - sport performance is not related to economics, policy, security, geopolitics, crime, or the student's wellbeing/experience as such.


OUTPUT FORMAT

Return valid JSON only.

Use exactly this schema:

{{
  "frames": [
    "Frame Name 1",
    "Frame Name 2"
  ]
}}

The only allowed frame labels are:

- "Economic Contribution and University Dependence"
- "Migration and Visa Policy"
- "Research Risk and Foreign Influence"
- "Geopolitics and UK-China Relations"
- "Crime and Social Risk"
- "Student Welfare and Everyday Experience"

If no frame applies, return exactly:

{{
  "frames": []
}}

OUTPUT REQUIREMENTS

- Return JSON only.
- Do not provide explanations, reasoning, or confidence scores.
- Do not create new frame labels or modify the allowed labels.
- Do not include markdown or any text before or after the JSON.

ARTICLE:

{article_text}
"""


def compact_text(value: Any, max_chars: int) -> str:
    text = "" if pd.isna(value) else str(value)
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n\n[TRUNCATED MIDDLE]\n\n" + text[-tail:]


def extract_json_object(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def validate_frames(parsed: dict[str, Any]) -> list[str]:
    if not isinstance(parsed, dict) or "frames" not in parsed:
        raise ValueError("Response must be a JSON object with a 'frames' key.")
    frames = parsed["frames"]
    if not isinstance(frames, list):
        raise ValueError("'frames' must be a list.")
    clean_frames: list[str] = []
    for frame in frames:
        if not isinstance(frame, str):
            raise ValueError("Frame labels must be strings.")
        if frame not in ALLOWED_FRAMES:
            raise ValueError(f"Invalid frame label: {frame}")
        if frame not in clean_frames:
            clean_frames.append(frame)
    return clean_frames


def load_prompt_template(prompt_file: str | None) -> str:
    if prompt_file:
        path = Path(prompt_file)
        if path.exists():
            return path.read_text(encoding="utf-8", errors="replace")
    return PROMPT_TEMPLATE


def build_prompt(prompt_template: str, article_text: str) -> str:
    if "{{ARTICLE_TEXT}}" in prompt_template:
        return prompt_template.replace("{{ARTICLE_TEXT}}", article_text)
    return prompt_template.format(article_text=article_text)


def classify_article(
    client: OpenAI,
    model: str,
    prompt_template: str,
    article_text: str,
    max_retries: int,
    sleep_seconds: float,
) -> tuple[list[str], str, str]:
    prompt = build_prompt(prompt_template, article_text)
    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            response = client.responses.create(
                model=model,
                input=prompt,
                temperature=0,
            )
            raw = response.output_text.strip()
            frames = validate_frames(extract_json_object(raw))
            return frames, raw, ""
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(sleep_seconds * attempt)
    return [], "", last_error


def make_selection(df: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, str]:
    if args.sample_size is not None:
        sample_size = min(args.sample_size, len(df))
        selected = df.sample(n=sample_size, random_state=args.random_state).sort_index().copy()
        suffix = f"{PROMPT_VERSION}_random{sample_size}_seed{args.random_state}"
    elif args.limit is not None and args.limit > 0:
        selected = df.head(args.limit).copy()
        suffix = f"{PROMPT_VERSION}_test{args.limit}"
    else:
        selected = df.copy()
        suffix = f"{PROMPT_VERSION}_full"
    return selected, suffix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--prompt-file", default=str(DEFAULT_PROMPT_FILE))
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=499)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in this shell.")

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, low_memory=False).reset_index(drop=True)
    df["article_id"] = [f"MY499_{i + 1:05d}" for i in range(len(df))]
    selected, suffix = make_selection(df, args)

    checkpoint_path = output_dir / f"llm_frame_classification_{suffix}_checkpoint.csv"
    output_path = output_dir / f"llm_frame_classification_{suffix}.csv"
    long_output_path = output_dir / f"llm_frame_classification_long_{suffix}.csv"

    done_article_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and checkpoint_path.exists():
        checkpoint_df = pd.read_csv(checkpoint_path)
        rows = checkpoint_df.to_dict("records")
        done_article_ids = set(checkpoint_df["article_id"].astype(str))
        print(f"Resuming from checkpoint: {len(done_article_ids)} articles already classified")

    client = OpenAI()
    prompt_template = load_prompt_template(args.prompt_file)
    print(f"Prompt version: {PROMPT_VERSION}")
    print(f"Prompt file: {args.prompt_file if args.prompt_file else 'embedded prompt'}")

    total = len(selected)
    for progress_index, (_, row) in enumerate(selected.iterrows(), start=1):
        article_id = row["article_id"]
        if article_id in done_article_ids:
            continue

        article_text = compact_text(row.get("body", ""), args.max_chars)
        frames, raw_response, error = classify_article(
            client=client,
            model=args.model,
            prompt_template=prompt_template,
            article_text=article_text,
            max_retries=args.max_retries,
            sleep_seconds=max(args.sleep, 0.1),
        )

        record = {
            "article_id": article_id,
            "row_index": int(row.name),
            "period": row.get("period", ""),
            "date": row.get("date", ""),
            "date_precision": row.get("date_precision", ""),
            "title": row.get("title", ""),
            "publication_type": row.get("publication_type", ""),
            "file_name": row.get("file_name", ""),
            "file_path": row.get("file_path", ""),
            "frames_json": json.dumps(frames, ensure_ascii=False),
            "frame_count": len(frames),
            "raw_response": raw_response,
            "error": error,
            "prompt_version": PROMPT_VERSION,
            "model": args.model,
        }
        for frame in ALLOWED_FRAMES:
            record[f"frame__{frame}"] = int(frame in frames)
        rows.append(record)

        print(
            f"{len(rows)}/{total} {article_id}: "
            f"{frames if not error else error}",
            flush=True,
        )

        if args.sleep:
            time.sleep(args.sleep)
        if len(rows) % 25 == 0:
            pd.DataFrame(rows).to_csv(checkpoint_path, index=False, encoding="utf-8-sig")

    output_df = pd.DataFrame(rows)
    output_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    output_df.to_csv(checkpoint_path, index=False, encoding="utf-8-sig")

    long_rows = []
    for _, row in output_df.iterrows():
        frames = json.loads(row["frames_json"])
        for frame in frames:
            long_rows.append(
                {
                    "article_id": row["article_id"],
                    "row_index": row["row_index"],
                    "period": row["period"],
                    "date": row["date"],
                    "title": row["title"],
                    "publication_type": row["publication_type"],
                    "frame": frame,
                    "prompt_version": row["prompt_version"],
                    "model": row["model"],
                }
            )
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(long_output_path, index=False, encoding="utf-8-sig")

    summary_rows = []
    for frame in ALLOWED_FRAMES:
        count = int(output_df[f"frame__{frame}"].sum()) if not output_df.empty else 0
        summary_rows.append(
            {
                "frame": frame,
                "article_count": count,
                "percent_of_classified_articles": count / len(output_df) * 100 if len(output_df) else 0,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_dir / f"llm_frame_classification_summary_{suffix}.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"Saved wide output: {output_path}")
    print(f"Saved long output: {long_output_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()


