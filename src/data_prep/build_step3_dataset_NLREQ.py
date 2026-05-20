import json
import random
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple


def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return s
    return (
        s.replace("\u201c", '"')
         .replace("\u201d", '"')
         .replace("\u2018", "'")
         .replace("\u2019", "'")
         .replace("\xa0", " ")
         .strip()
    )


def split_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def find_context_sentence(transcript: str, source_quote: str) -> str:
    transcript = normalize_text(transcript)
    source_quote = normalize_text(source_quote)

    if not transcript or not source_quote:
        return source_quote

    sentences = split_sentences(transcript)

    for sent in sentences:
        if source_quote in sent:
            return sent

    source_quote_lower = source_quote.lower()
    for sent in sentences:
        if source_quote_lower in sent.lower():
            return sent

    return source_quote


def build_context_window(sentence: str, transcript: str) -> str:
    sentence = normalize_text(sentence)
    transcript = normalize_text(transcript)

    if not sentence:
        return ""
    if not transcript:
        return sentence

    sentences = split_sentences(transcript)

    for i, s in enumerate(sentences):
        if sentence in s or s in sentence:
            prev_s = sentences[i - 1] if i > 0 else ""
            next_s = sentences[i + 1] if i < len(sentences) - 1 else ""
            return " ".join([x for x in [prev_s, s, next_s] if x]).strip()

    return sentence


def make_step3_input(
    description: str,
    source_quote: str = "",
    context_window: str = "",
    transcript: str = "",
    include_description: bool = True,
    include_source_quote: bool = False,
    include_context: bool = False,
    include_full_transcript: bool = False,
) -> str:
    parts: List[str] = []

    if include_description:
        parts.extend([
            "Requirement:",
            normalize_text(description),
        ])

    if include_source_quote and source_quote:
        parts.extend([
            "",
            "Source quote:",
            normalize_text(source_quote),
        ])

    if include_context and context_window:
        parts.extend([
            "",
            "Context (previous, current, next sentence):",
            normalize_text(context_window),
        ])

    if include_full_transcript and transcript:
        parts.extend([
            "",
            "Transcript:",
            normalize_text(transcript),
        ])

    return "\n".join(parts).strip()


def _parse_requirements_from_task(task: Dict[str, Any]) -> Tuple[str, List[Dict[str, str]]]:
    data = task.get("data", {})
    transcript = normalize_text(data.get("text", "") or "")
    if not transcript:
        return "", []

    regions: Dict[str, Dict[str, Any]] = {}

    for ann in task.get("annotations", []):
        for r in ann.get("result", []):
            rid = r.get("id")
            if rid is None:
                continue
            regions.setdefault(rid, {})

            rtype = r.get("type")
            value = r.get("value", {})

            if rtype == "labels" and r.get("from_name") == "requirement_type":
                labels = value.get("labels", [])
                quote = value.get("text", "")
                if isinstance(quote, list):
                    quote = " ".join(quote)
                regions[rid]["labels"] = labels
                regions[rid]["source_quote"] = normalize_text(quote or "")

            elif rtype == "textarea" and r.get("from_name") == "requirement_desc":
                desc = value.get("text", "")
                if isinstance(desc, list):
                    desc = desc[0] if desc else ""
                regions[rid]["description"] = normalize_text(desc or "")

    reqs: List[Dict[str, str]] = []
    for info in regions.values():
        labels = info.get("labels", [])
        desc = info.get("description", "")
        quote = info.get("source_quote", "")

        if not labels or not desc:
            continue

        lab = (labels[0] or "").lower()
        rtype = "non-functional" if "non" in lab else "functional"

        reqs.append({
            "description": desc,
            "type": rtype,
            "source_quote": quote,
        })

    return transcript, reqs


def build_step3_dataset(
    ls_path: str,
    out_dir: str,
    train_ratio: float = 0.7,
    seed: int = 42,
    include_description: bool = True,
    include_source_quote: bool = False,
    include_context: bool = False,
    include_full_transcript: bool = False,
    duplicate_nf_train: int = 0,
):
    raw_tasks = json.loads(Path(ls_path).read_text(encoding="utf-8"))

    random.seed(seed)
    random.shuffle(raw_tasks)

    split_idx = int(len(raw_tasks) * train_ratio)
    train_tasks = raw_tasks[:split_idx]
    eval_tasks = raw_tasks[split_idx:]

    def build_records(tasks: List[Dict[str, Any]], apply_nf_duplication: bool) -> List[Dict[str, str]]:
        records: List[Dict[str, str]] = []

        for task in tasks:
            transcript, reqs = _parse_requirements_from_task(task)
            if not transcript:
                continue

            for r in reqs:
                context_sentence = find_context_sentence(transcript, r["source_quote"])
                context_window = build_context_window(context_sentence, transcript) if include_context else ""

                text = make_step3_input(
                    description=r["description"],
                    source_quote=r["source_quote"],
                    context_window=context_window,
                    transcript=transcript,
                    include_description=include_description,
                    include_source_quote=include_source_quote,
                    include_context=include_context,
                    include_full_transcript=include_full_transcript,
                )

                record = {
                    "text": text,
                    "label": r["type"],
                }

                records.append(record)

                if apply_nf_duplication and duplicate_nf_train > 0 and r["type"] == "non-functional":
                    for _ in range(duplicate_nf_train):
                        records.append(record.copy())

        return records

    train_records = build_records(train_tasks, apply_nf_duplication=True)
    eval_records = build_records(eval_tasks, apply_nf_duplication=False)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_path = out_path / "train.jsonl"
    eval_path = out_path / "eval.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(eval_path, "w", encoding="utf-8") as f:
        for r in eval_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def count_labels(records: List[Dict[str, str]]) -> Dict[str, int]:
        counts = {"functional": 0, "non-functional": 0}
        for r in records:
            lbl = r["label"]
            if lbl in counts:
                counts[lbl] += 1
        return counts

    train_counts = count_labels(train_records)
    eval_counts = count_labels(eval_records)

    print(f"Wrote {len(train_records)} train examples to {train_path}")
    print(f"Wrote {len(eval_records)} eval examples to {eval_path}")
    print("Settings:")
    print(f"  train_ratio={train_ratio}")
    print(f"  seed={seed}")
    print(f"  include_description={include_description}")
    print(f"  include_source_quote={include_source_quote}")
    print(f"  include_context={include_context}")
    print(f"  include_full_transcript={include_full_transcript}")
    print(f"  duplicate_nf_train={duplicate_nf_train}")
    print("Train label distribution:")
    print(f"  functional={train_counts['functional']}")
    print(f"  non-functional={train_counts['non-functional']}")
    print("Eval label distribution:")
    print(f"  functional={eval_counts['functional']}")
    print(f"  non-functional={eval_counts['non-functional']}")


if __name__ == "__main__":
    build_step3_dataset(
        ls_path="data/raw/export_v2_1144lb_normalized.json",
        out_dir="data/processed/step3_type_cls_v3data",
        train_ratio=0.7,
        seed=42,
        include_description=True,
        include_source_quote=False,
        include_context=False,
        include_full_transcript=False,
        duplicate_nf_train=5,
    )