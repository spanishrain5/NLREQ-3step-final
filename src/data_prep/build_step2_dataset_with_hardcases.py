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


def tokenize_for_length(text: str) -> List[str]:
    text = normalize_text(text).lower()
    return re.findall(r"[a-zA-Z0-9]+(?:['-][a-zA-Z0-9]+)?", text)


def split_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def find_context_window(transcript: str, source_quote: str) -> str:
    transcript = normalize_text(transcript)
    source_quote = normalize_text(source_quote)

    if not transcript or not source_quote:
        return source_quote

    sentences = split_sentences(transcript)
    if not sentences:
        return source_quote

    match_idx = None

    for i, sent in enumerate(sentences):
        if source_quote in sent:
            match_idx = i
            break

    if match_idx is None:
        source_quote_lower = source_quote.lower()
        for i, sent in enumerate(sentences):
            if source_quote_lower in sent.lower():
                match_idx = i
                break

    if match_idx is None:
        return source_quote

    start = max(0, match_idx - 1)
    end = min(len(sentences), match_idx + 2)
    return " ".join(sentences[start:end])


def evidence_needs_context(
    source_quote: str,
    short_evidence_max_words: int = 2,
    underspecified_max_words: int = 4,
) -> bool:
    quote = normalize_text(source_quote)
    if not quote:
        return False

    tokens = tokenize_for_length(quote)
    token_count = len(tokens)

    if token_count == 0:
        return False

    if token_count <= short_evidence_max_words:
        return True

    if token_count > underspecified_max_words:
        return False

    lower_tokens = [t.lower() for t in tokens]

    action_markers = {
        "shall", "should", "must", "can", "could", "may", "will",
        "allow", "support", "provide", "display", "show", "create",
        "update", "delete", "export", "import", "integrate", "record",
        "flag", "assign", "schedule", "search", "upload", "validate",
        "sync", "save", "preserve", "link", "filter", "track", "handle",
        "require", "enforce", "maintain", "prevent", "version",
        "generate", "use", "keep", "make", "ensure"
    }

    if any(tok in action_markers for tok in lower_tokens):
        return False

    clause_starters = {
        "the", "a", "an", "it", "this", "that", "these", "those", "there", "we", "i"
    }
    if lower_tokens[0] in clause_starters:
        return False

    return True


def is_short_evidence(source_quote: str, short_evidence_dup_max_words: int) -> bool:
    if short_evidence_dup_max_words <= 0:
        return False
    return 0 < len(tokenize_for_length(source_quote)) <= short_evidence_dup_max_words


def is_negation_prevention_gold(description: str) -> bool:
    text = normalize_text(description).lower()
    if not text:
        return False

    patterns = [
        r"\bprevent(?:s|ed|ing)?\b",
        r"\bavoid(?:s|ed|ing)?\b",
        r"\bwithout\b",
        r"\bshall\s+not\b",
        r"\bmust\s+not\b",
        r"\bshould\s+not\b",
        r"\bcannot\b",
        r"\bcan\s+not\b",
        r"\bcan't\b",
        r"\bdo\s+not\b",
        r"\bdon't\b",
        r"\bdoes\s+not\b",
        r"\bno\s+more\s+than\b",
        r"\bno\s+less\s+than\b",
        r"\blimited\b",
        r"\bbe\s+limited\b",
        r"\blimit(?:ed|ing)?\b",
        r"\bminimum\b",
        r"\bmaximum\b",
        r"\bat\s+least\b",
        r"\bat\s+most\b",
        r"\bnot\s+require\b",
        r"\bnot\s+be\b",
        r"\bnot\s+tracked\b",
        r"\bnot\s+punish\b",
        r"\bnot\s+use\b",
        r"\bnot\s+allow\b",
        r"\bnot\s+lose\b",
        r"\bnot\s+slow(?:ed)?\b",
    ]

    return any(re.search(pattern, text) for pattern in patterns)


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


def make_step2_input(
    source_quote: str,
    context_window: str = "",
    transcript: str = "",
    include_source_quote: bool = True,
    include_context: bool = True,
    include_full_transcript: bool = False,
) -> str:
    parts = [
        "Convert the evidence to one formal software requirement sentence.",
        "Rewrite only the requirement expressed in the Evidence.",
        "Use the context only to clarify the evidence when needed.",
        "Do not rewrite a different requirement from the context.",
        "Do not combine multiple requirements into one.",
        "Preserve the original meaning exactly, including negation, prevention, constraints, qualifiers, scope, and affected objects.",
        "Do not generalize or shorten the requirement.",
        "Output only the requirement sentence."
    ]

    if include_source_quote:
        parts.extend([
            "",
            "Evidence:",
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


def load_hardcase_records(hardcases_path: str) -> List[Dict[str, str]]:
    path = Path(hardcases_path)
    if not path.exists():
        raise FileNotFoundError(f"Hardcases file not found: {hardcases_path}")

    records: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Hardcases line {line_no} is not a JSON object.")
            if "input_text" not in obj or "target_text" not in obj:
                raise ValueError(
                    f"Hardcases line {line_no} must contain 'input_text' and 'target_text'."
                )
            records.append({
                "input_text": normalize_text(obj["input_text"]),
                "target_text": normalize_text(obj["target_text"]),
            })
    return records


def build_step2_dataset(
    ls_path: str,
    out_dir: str,
    train_ratio: float = 0.7,
    seed: int = 42,
    include_source_quote: bool = True,
    include_context: bool = True,
    include_full_transcript: bool = False,
    duplicate_nf_train: int = 0,
    duplicate_negation_train: int = 0,
    duplicate_short_evidence_train: int = 0,
    short_evidence_dup_max_words: int = 2,
    short_evidence_max_words: int = 2,
    underspecified_max_words: int = 5,
    log_context_examples: int = 10,
    include_hardcases_train: bool = False,
    hardcases_path: str = "",
    hardcases_repeat_train: int = 1,
):
    raw_tasks = json.loads(Path(ls_path).read_text(encoding="utf-8"))

    random.seed(seed)
    random.shuffle(raw_tasks)

    split_idx = int(len(raw_tasks) * train_ratio)
    train_tasks = raw_tasks[:split_idx]
    eval_tasks = raw_tasks[split_idx:]

    def build_records(
        tasks: List[Dict[str, Any]],
        apply_train_duplication: bool,
        split_name: str,
    ) -> List[Dict[str, str]]:
        records: List[Dict[str, str]] = []

        context_yes_count = 0
        context_no_count = 0
        context_yes_examples: List[str] = []
        context_no_examples: List[str] = []

        negation_count = 0
        negation_examples: List[str] = []
        short_evidence_count = 0
        short_evidence_examples: List[str] = []

        nf_dup_added = 0
        negation_dup_added = 0
        short_evidence_dup_added = 0

        for task in tasks:
            transcript, reqs = _parse_requirements_from_task(task)
            if not transcript:
                continue

            for r in reqs:
                raw_context_window = find_context_window(transcript, r["source_quote"])

                should_include_context = (
                    include_context and
                    evidence_needs_context(
                        r["source_quote"],
                        short_evidence_max_words=short_evidence_max_words,
                        underspecified_max_words=underspecified_max_words,
                    )
                )

                if should_include_context:
                    context_yes_count += 1
                    if len(context_yes_examples) < log_context_examples:
                        context_yes_examples.append(r["source_quote"])
                else:
                    context_no_count += 1
                    if len(context_no_examples) < log_context_examples:
                        context_no_examples.append(r["source_quote"])

                is_negation = is_negation_prevention_gold(r["description"])
                if is_negation:
                    negation_count += 1
                    if len(negation_examples) < log_context_examples:
                        negation_examples.append(r["description"])

                is_short = is_short_evidence(
                    r["source_quote"],
                    short_evidence_dup_max_words=short_evidence_dup_max_words,
                )
                if is_short:
                    short_evidence_count += 1
                    if len(short_evidence_examples) < log_context_examples:
                        short_evidence_examples.append(r["source_quote"])

                context_window = raw_context_window if should_include_context else ""

                input_text = make_step2_input(
                    source_quote=r["source_quote"],
                    context_window=context_window,
                    transcript=transcript,
                    include_source_quote=include_source_quote,
                    include_context=should_include_context,
                    include_full_transcript=include_full_transcript,
                )

                target_text = normalize_text(r["description"])

                record = {
                    "input_text": input_text,
                    "target_text": target_text,
                }

                records.append(record)

                if apply_train_duplication:
                    if duplicate_nf_train > 0 and r["type"] == "non-functional":
                        for _ in range(duplicate_nf_train):
                            records.append(record.copy())
                            nf_dup_added += 1

                    if duplicate_negation_train > 0 and is_negation:
                        for _ in range(duplicate_negation_train):
                            records.append(record.copy())
                            negation_dup_added += 1

                    if duplicate_short_evidence_train > 0 and is_short:
                        for _ in range(duplicate_short_evidence_train):
                            records.append(record.copy())
                            short_evidence_dup_added += 1

        total_before_dup = context_yes_count + context_no_count
        pct_with_context = (
            (context_yes_count / total_before_dup) * 100.0
            if total_before_dup > 0 else 0.0
        )
        negation_pct = (
            (negation_count / total_before_dup) * 100.0
            if total_before_dup > 0 else 0.0
        )
        short_evidence_pct = (
            (short_evidence_count / total_before_dup) * 100.0
            if total_before_dup > 0 else 0.0
        )

        print(f"\nContext usage summary ({split_name}):")
        print(f"  examples_before_duplication={total_before_dup}")
        print(f"  with_context={context_yes_count}")
        print(f"  without_context={context_no_count}")
        print(f"  pct_with_context={pct_with_context:.2f}%")

        print(f"  sample_with_context ({len(context_yes_examples)}):")
        for ex in context_yes_examples:
            print(f"    - {ex}")

        print(f"  sample_without_context ({len(context_no_examples)}):")
        for ex in context_no_examples:
            print(f"    - {ex}")

        print(f"\nNegation/prevention summary ({split_name}):")
        print(f"  negation_prevention_examples={negation_count}")
        print(f"  pct_negation_prevention={negation_pct:.2f}%")
        print(f"  sample_negation_prevention ({len(negation_examples)}):")
        for ex in negation_examples:
            print(f"    - {ex}")

        print(f"\nShort evidence summary ({split_name}):")
        print(f"  short_evidence_examples={short_evidence_count}")
        print(f"  pct_short_evidence={short_evidence_pct:.2f}%")
        print(f"  short_evidence_dup_max_words={short_evidence_dup_max_words}")
        print(f"  sample_short_evidence ({len(short_evidence_examples)}):")
        for ex in short_evidence_examples:
            print(f"    - {ex}")

        if apply_train_duplication:
            print(f"\nDuplication summary ({split_name}):")
            print(f"  nf_duplicates_added={nf_dup_added}")
            print(f"  negation_duplicates_added={negation_dup_added}")
            print(f"  short_evidence_duplicates_added={short_evidence_dup_added}")
            print(f"  total_after_duplication={len(records)}")

        return records

    train_records = build_records(
        train_tasks,
        apply_train_duplication=True,
        split_name="train",
    )
    eval_records = build_records(
        eval_tasks,
        apply_train_duplication=False,
        split_name="eval",
    )

    hardcases_added = 0
    hardcases_unique = 0
    if include_hardcases_train:
        if not hardcases_path:
            raise ValueError(
                "include_hardcases_train=True requires hardcases_path to be provided."
            )
        if hardcases_repeat_train <= 0:
            raise ValueError("hardcases_repeat_train must be >= 1.")

        hardcase_records = load_hardcase_records(hardcases_path)
        hardcases_unique = len(hardcase_records)
        for _ in range(hardcases_repeat_train):
            for record in hardcase_records:
                train_records.append(record.copy())
                hardcases_added += 1

        print("\nHardcases summary (train):")
        print(f"  hardcases_path={hardcases_path}")
        print(f"  hardcases_unique={hardcases_unique}")
        print(f"  hardcases_repeat_train={hardcases_repeat_train}")
        print(f"  hardcases_added={hardcases_added}")
        print(f"  train_total_after_hardcases={len(train_records)}")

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

    print(f"\nWrote {len(train_records)} train examples to {train_path}")
    print(f"Wrote {len(eval_records)} eval examples to {eval_path}")
    print("Settings:")
    print(f"  train_ratio={train_ratio}")
    print(f"  seed={seed}")
    print(f"  include_source_quote={include_source_quote}")
    print(f"  include_context={include_context}")
    print(f"  include_full_transcript={include_full_transcript}")
    print(f"  duplicate_nf_train={duplicate_nf_train}")
    print(f"  duplicate_negation_train={duplicate_negation_train}")
    print(f"  duplicate_short_evidence_train={duplicate_short_evidence_train}")
    print(f"  short_evidence_dup_max_words={short_evidence_dup_max_words}")
    print(f"  short_evidence_max_words={short_evidence_max_words}")
    print(f"  underspecified_max_words={underspecified_max_words}")
    print(f"  log_context_examples={log_context_examples}")
    print(f"  include_hardcases_train={include_hardcases_train}")
    print(f"  hardcases_path={hardcases_path}")
    print(f"  hardcases_repeat_train={hardcases_repeat_train}")


if __name__ == "__main__":
    build_step2_dataset(
        ls_path="data/raw/export_v2_1144lb_normalized.json",
        out_dir="data/processed/step2_rewrite_v2data",
        train_ratio=0.7,
        seed=42,
        include_source_quote=True,
        include_context=True,
        include_full_transcript=False,
        duplicate_nf_train=2,
        duplicate_negation_train=2,
        duplicate_short_evidence_train=2,
        short_evidence_dup_max_words=2,
        short_evidence_max_words=6,
        underspecified_max_words=6,
        log_context_examples=10,
        include_hardcases_train=False,
        hardcases_path="data/processed/step2_negation_hardcases_40.jsonl",
        hardcases_repeat_train=1,
    )
