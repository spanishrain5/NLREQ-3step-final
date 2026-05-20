import json
import random
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple

PROJECT_ROOT = Path("/home/user2/NLREQ")

FILLER_FRAGMENTS = {
    "ok", "okay", "sure", "uh", "um", "hmm", "hm", "yeah", "yes",
    "also", "so", "right", "well", "honestly", "basically", "like"
}

REQUIREMENT_CUES = [
    "should", "must", "need", "needs", "has to", "have to",
    "can't", "cannot", "shouldn't", "shall",
    "under ", "within ", "no more than", "at least",
    "support", "handle", "provide", "enforce", "prevent",
    "allow", "maintain", "ensure", "validate", "protect",
    "fast", "secure", "reliable", "availability", "uptime",
]

CONTEXT_LEADIN_PREFIXES = [
    "multiple places",
    "document type is",
    "then classification",
    "for some clients",
    "right now",
    "well",
    "yes, at least",
    "could you explain",
    "analyst:",
    "part of me wants",
    "that's especially important",
    "imagine two people",
    "orders by date",
    "incidents can stay",
]

CLAUSE_STARTERS = [
    "the system", "it", "this", "that", "there", "we", "i", "you",
    "so", "and", "but", "if", "when", "for", "use", "keep", "make",
    "let", "show", "support", "allow", "provide", "generate", "assign",
    "link", "schedule", "flag", "store", "build", "enforce", "handle",
    "prevent", "validate", "track", "create", "request", "get",
]

def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return s
    return (
        s.replace("\u201c", '"')
         .replace("\u201d", '"')
         .replace("\u2018", "'")
         .replace("\u2019", "'")
         .replace("\xa0", " ")
         .replace("\r\n", "\n")
         .replace("\r", "\n")
         .strip()
    )


def normalize_for_match(s: str) -> str:
    s = normalize_text(s or "")
    s = s.lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def split_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def split_transcript_into_turns(transcript: str) -> List[Tuple[str, str]]:
    transcript = normalize_text(transcript)
    if not transcript:
        return []

    lines = [line.strip() for line in transcript.splitlines() if line.strip()]
    turns: List[Tuple[str, str]] = []

    current_speaker = None
    current_text_parts: List[str] = []
    speaker_re = re.compile(r"^([A-Za-z][A-Za-z\s()/-]*?):\s*(.*)$")

    for line in lines:
        m = speaker_re.match(line)
        if m:
            if current_speaker is not None:
                turns.append((current_speaker, " ".join(current_text_parts).strip()))
            current_speaker = m.group(1).strip()
            current_text_parts = [m.group(2).strip()]
        else:
            if current_speaker is not None:
                current_text_parts.append(line)

    if current_speaker is not None:
        turns.append((current_speaker, " ".join(current_text_parts).strip()))

    return turns


def is_stakeholder_speaker(speaker: str) -> bool:
    s = (speaker or "").lower()
    return (
        ("stakeholder" in s)
        or ("participant" in s)
        or ("client" in s)
        or ("user" in s)
        or ("representative" in s)
        or ("manager" in s)
        or ("agent" in s)
        or ("technician" in s)
        or ("teacher" in s)
        or ("operator" in s)
        or ("customer" in s)
    ) and ("analyst" not in s)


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
        reqs.append({"description": desc, "type": rtype, "source_quote": quote})

    return transcript, reqs


def starts_with_context_leadin(chunk: str) -> bool:
    c = normalize_text(chunk).lower().strip()
    if not c:
        return False
    c = re.sub(r"^[\"'“”‘’(\[]+", "", c).strip()
    return any(c.startswith(prefix) for prefix in CONTEXT_LEADIN_PREFIXES)


def is_low_value_fragment(chunk: str) -> bool:
    c = normalize_text(chunk).lower().strip(" .,:;!?-–—\"'")
    if not c:
        return True
    tokens = c.split()
    if not tokens:
        return True
    if c in FILLER_FRAGMENTS:
        return True
    if len(tokens) <= 2 and tokens[0] in FILLER_FRAGMENTS:
        return True
    if len(tokens) == 1 and len(tokens[0]) <= 10:
        return True
    return False


def looks_requirement_like(chunk: str) -> bool:
    c = normalize_text(chunk).lower()
    toks = c.split()
    if len(toks) >= 4:
        return True
    return any(cue in c for cue in REQUIREMENT_CUES)


def split_list_items(text: str, min_words: int = 2) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    items = []
    for part in re.split(r",\s+|;\s+", text):
        part = normalize_text(part.strip(" ,.;:-"))
        if not part:
            continue
        if len(part.split()) < min_words:
            continue
        items.append(part)
    return items


def split_coordinated_actions(text: str, min_words: int = 2) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    lowered = text.lower()
    if not any(cue in lowered for cue in REQUIREMENT_CUES):
        return []

    parts = []

    raw_parts = re.split(r",\s+(?:and\s+|or\s+)?|;\s+(?:and\s+|or\s+)?", text)
    for part in raw_parts:
        part = normalize_text(part.strip(" ,.;:-"))
        if not part:
            continue
        if len(part.split()) < min_words:
            continue
        first = part.lower().split()[0]
        if first in CLAUSE_STARTERS or any(cue in part.lower() for cue in REQUIREMENT_CUES):
            parts.append(part)
    return parts


def make_atomic_candidate_chunks(
    sentence: str,
    split_colon_items: bool = True,
    min_colon_item_words: int = 2,
    split_comma_items: bool = True,
    min_comma_item_words: int = 2,
    enable_atomic_clause_splitting: bool = True,
    min_atomic_clause_words: int = 2,
) -> List[str]:
    sentence = normalize_text(sentence)
    if not sentence:
        return []

    candidates = {sentence}

    for part in re.split(r"[;]", sentence):
        part = normalize_text(part)
        if part:
            candidates.add(part)

    if ":" in sentence:
        left, right = sentence.split(":", 1)
        left = normalize_text(left)
        right = normalize_text(right)
        if left:
            candidates.add(left)
        if right:
            candidates.add(right)
        if split_colon_items:
            for item in split_list_items(right, min_words=min_colon_item_words):
                candidates.add(item)

    if split_comma_items:
        for item in split_list_items(sentence, min_words=min_comma_item_words):
            candidates.add(item)

    if enable_atomic_clause_splitting:
        for item in split_coordinated_actions(sentence, min_words=min_atomic_clause_words):
            candidates.add(item)

    cleaned = []
    seen = set()
    for c in candidates:
        c = normalize_text(c.strip(" ,.;:-"))
        if not c:
            continue
        key = c.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(c)
    return cleaned


def make_sentence_windows(sentences: List[str], max_window_size: int = 2) -> List[str]:
    out: List[str] = []
    seen = set()
    n = len(sentences)
    for start in range(n):
        for size in range(1, max_window_size + 1):
            end = start + size
            if end > n:
                break
            window = normalize_text(" ".join(sentences[start:end]))
            if not window:
                continue
            key = window.lower()
            if key not in seen:
                seen.add(key)
                out.append(window)
    return out


def chunk_matches_quote(chunk: str, quote: str, min_token_overlap_ratio: float = 0.6) -> bool:
    chunk_n = normalize_for_match(chunk)
    quote_n = normalize_for_match(quote)
    if not chunk_n or not quote_n:
        return False
    if chunk_n == quote_n or chunk_n in quote_n or quote_n in chunk_n:
        return True

    chunk_toks = set(re.findall(r"\w+", chunk_n))
    quote_toks = set(re.findall(r"\w+", quote_n))
    if not chunk_toks or not quote_toks:
        return False

    overlap = len(chunk_toks & quote_toks)
    overlap_ratio = overlap / max(1, len(chunk_toks))
    return overlap_ratio >= min_token_overlap_ratio


def label_chunk(chunk: str, quotes: List[str]) -> str:
    for q in quotes:
        if chunk_matches_quote(chunk, q):
            return "requirement"
    return "not_requirement"


def count_distinct_gold_matches(chunk: str, quotes: List[str]) -> int:
    norm_matches = set()
    for q in quotes:
        if chunk_matches_quote(chunk, q):
            norm_matches.add(normalize_for_match(q))
    return len(norm_matches)


def format_record_text(
    candidate: str,
    context: str = "",
    speaker: str = "",
    include_context_sentence: bool = True,
    include_speaker_prefix: bool = False,
) -> str:
    lines: List[str] = []
    if include_speaker_prefix and speaker:
        lines.append(f"Speaker: {speaker}")
    lines.append(f"Candidate: {candidate}")
    if include_context_sentence and context:
        lines.append(f"Context: {context}")
    return "\n".join(lines)

def build_step1_inputs_from_transcript(
    transcript: str,
    quotes: List[str],
    include_context_sentence: bool = True,
    include_speaker_prefix: bool = False,
    min_chunk_words: int = 1,
    max_chunk_words: int = 40,
    include_multi_sentence_windows: bool = True,
    max_sentence_window_size: int = 1,
    heuristic_min_chunk_words: int = 3,
    filter_low_value_fragments: bool = True,
    require_requirement_like_non_gold: bool = True,
    split_comma_items: bool = True,
    min_comma_item_words: int = 2,
    split_colon_items: bool = True,
    min_colon_item_words: int = 2,
    filter_context_leadins: bool = True,
    enable_atomic_clause_splitting: bool = True,
    min_atomic_clause_words: int = 2,
    drop_multi_gold_heuristics: bool = True,
    max_distinct_golds_per_heuristic_positive: int = 1,
):
    results = []

    gold_quote_set = {normalize_for_match(q) for q in quotes if q}
    turns = split_transcript_into_turns(transcript)

    for speaker, utterance in turns:
        if not is_stakeholder_speaker(speaker):
            continue

        sentences = split_sentences(utterance)
        if not sentences:
            continue

        units = list(sentences)
        if include_multi_sentence_windows and max_sentence_window_size > 1:
            units = make_sentence_windows(sentences, max_window_size=max_sentence_window_size)

        for sent in units:
            sent = normalize_text(sent)
            if not sent:
                continue

            chunks = make_atomic_candidate_chunks(
                sent,
                split_colon_items=split_colon_items,
                min_colon_item_words=min_colon_item_words,
                split_comma_items=split_comma_items,
                min_comma_item_words=min_comma_item_words,
                enable_atomic_clause_splitting=enable_atomic_clause_splitting,
                min_atomic_clause_words=min_atomic_clause_words,
            )

            if sent not in chunks:
                chunks.append(sent)

            for chunk in chunks:
                chunk = normalize_text(chunk)
                if not chunk:
                    continue

                norm_chunk = normalize_for_match(chunk)
                is_exact_gold = norm_chunk in gold_quote_set

                n_words = len(chunk.split())
                effective_min_words = min_chunk_words if is_exact_gold else heuristic_min_chunk_words

                if n_words < effective_min_words or n_words > max_chunk_words:
                    continue

                if not is_exact_gold:
                    if filter_low_value_fragments and is_low_value_fragment(chunk):
                        continue
                    if filter_context_leadins and starts_with_context_leadin(chunk):
                        continue
                    if require_requirement_like_non_gold and n_words < 4 and not looks_requirement_like(chunk):
                        continue

                label = label_chunk(chunk, quotes)

                if (
                    not is_exact_gold
                    and drop_multi_gold_heuristics
                    and label == "requirement"
                    and count_distinct_gold_matches(chunk, quotes) > max_distinct_golds_per_heuristic_positive
                ):
                    continue

                text = format_record_text(
                    candidate=chunk,
                    context=sent,
                    speaker=speaker,
                    include_context_sentence=include_context_sentence,
                    include_speaker_prefix=include_speaker_prefix,
                )

                results.append({
                    "text": text,
                    "label": label,
                    "candidate": chunk,
                    "context": sent,
                    "speaker": speaker,
                })

    return results

def build_step1_dataset(
    ls_path: str,
    out_dir: str,
    train_ratio: float = 0.7,
    seed: int = 42,
    include_context_sentence: bool = True,
    include_speaker_prefix: bool = False,
    duplicate_positive_train: int = 0,
    min_chunk_words: int = 1,
    max_chunk_words: int = 40,
    include_gold_source_quotes: bool = True,
    include_multi_sentence_windows: bool = True,
    max_sentence_window_size: int = 1,
    allow_cross_speaker_gold_quotes: bool = True,
    heuristic_min_chunk_words: int = 3,
    filter_low_value_fragments: bool = True,
    require_requirement_like_non_gold: bool = True,
    split_comma_items: bool = True,
    min_comma_item_words: int = 2,
    split_colon_items: bool = True,
    min_colon_item_words: int = 2,
    filter_context_leadins: bool = True,
    enable_atomic_clause_splitting: bool = True,
    min_atomic_clause_words: int = 2,
    drop_multi_gold_heuristics: bool = True,
    max_distinct_golds_per_heuristic_positive: int = 1,
):
    raw_tasks = json.loads(Path(ls_path).read_text(encoding="utf-8"))

    random.seed(seed)
    random.shuffle(raw_tasks)

    split_idx = int(len(raw_tasks) * train_ratio)
    train_tasks = raw_tasks[:split_idx]
    eval_tasks = raw_tasks[split_idx:]

    def build_records(tasks: List[Dict[str, Any]], apply_positive_duplication: bool) -> List[Dict[str, str]]:
        records: List[Dict[str, str]] = []
        seen_records = set()

        def add_record(text: str, label: str, allow_duplication: bool = True):
            key = (text, label)
            if key in seen_records:
                return
            seen_records.add(key)
            record = {"text": text, "label": label}
            records.append(record)
            if apply_positive_duplication and allow_duplication and duplicate_positive_train > 0 and label == "requirement":
                for _ in range(duplicate_positive_train):
                    records.append(record.copy())

        
        for task in tasks:
            transcript, reqs = _parse_requirements_from_task(task)
            if not transcript:
                continue

            quotes = [normalize_text(r["source_quote"]) for r in reqs if r.get("source_quote", "").strip()]

            if include_gold_source_quotes:
                for q in quotes:
                    if not q:
                        continue
                    if not allow_cross_speaker_gold_quotes and "analyst:" in q.lower():
                        continue
                    if len(q.split()) > max_chunk_words:
                        continue

                    add_record(
                        format_record_text(
                            candidate=q,
                            context=q,
                            speaker="",
                            include_context_sentence=include_context_sentence,
                            include_speaker_prefix=False,
                        ),
                        "requirement",
                    )

            inputs = build_step1_inputs_from_transcript(
                transcript=transcript,
                quotes=quotes,
                include_context_sentence=include_context_sentence,
                include_speaker_prefix=include_speaker_prefix,
                min_chunk_words=min_chunk_words,
                max_chunk_words=max_chunk_words,
                include_multi_sentence_windows=include_multi_sentence_windows,
                max_sentence_window_size=max_sentence_window_size,
                heuristic_min_chunk_words=heuristic_min_chunk_words,
                filter_low_value_fragments=filter_low_value_fragments,
                require_requirement_like_non_gold=require_requirement_like_non_gold,
                split_comma_items=split_comma_items,
                min_comma_item_words=min_comma_item_words,
                split_colon_items=split_colon_items,
                min_colon_item_words=min_colon_item_words,
                filter_context_leadins=filter_context_leadins,
                enable_atomic_clause_splitting=enable_atomic_clause_splitting,
                min_atomic_clause_words=min_atomic_clause_words,
                drop_multi_gold_heuristics=drop_multi_gold_heuristics,
                max_distinct_golds_per_heuristic_positive=max_distinct_golds_per_heuristic_positive,
            )

            for item in inputs:
                add_record(item["text"], item["label"])

        return records

    train_records = build_records(train_tasks, apply_positive_duplication=True)
    eval_records = build_records(eval_tasks, apply_positive_duplication=False)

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
        counts = {"requirement": 0, "not_requirement": 0}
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
    print(f"  include_context_sentence={include_context_sentence}")
    print(f"  include_speaker_prefix={include_speaker_prefix}")
    print(f"  duplicate_positive_train={duplicate_positive_train}")
    print(f"  min_chunk_words={min_chunk_words}")
    print(f"  heuristic_min_chunk_words={heuristic_min_chunk_words}")
    print(f"  max_chunk_words={max_chunk_words}")
    print(f"  include_gold_source_quotes={include_gold_source_quotes}")
    print(f"  include_multi_sentence_windows={include_multi_sentence_windows}")
    print(f"  max_sentence_window_size={max_sentence_window_size}")
    print(f"  allow_cross_speaker_gold_quotes={allow_cross_speaker_gold_quotes}")
    print(f"  filter_low_value_fragments={filter_low_value_fragments}")
    print(f"  require_requirement_like_non_gold={require_requirement_like_non_gold}")
    print(f"  split_comma_items={split_comma_items}")
    print(f"  min_comma_item_words={min_comma_item_words}")
    print(f"  split_colon_items={split_colon_items}")
    print(f"  min_colon_item_words={min_colon_item_words}")
    print(f"  filter_context_leadins={filter_context_leadins}")
    print(f"  enable_atomic_clause_splitting={enable_atomic_clause_splitting}")
    print(f"  min_atomic_clause_words={min_atomic_clause_words}")
    print(f"  drop_multi_gold_heuristics={drop_multi_gold_heuristics}")
    print(f"  max_distinct_golds_per_heuristic_positive={max_distinct_golds_per_heuristic_positive}")
    print("Train label distribution:")
    print(f"  requirement={train_counts['requirement']}")
    print(f"  not_requirement={train_counts['not_requirement']}")
    print("Eval label distribution:")
    print(f"  requirement={eval_counts['requirement']}")
    print(f"  not_requirement={eval_counts['not_requirement']}")


if __name__ == "__main__":
    build_step1_dataset(
        ls_path="data/raw/export_test_set_205lb.json",
        out_dir="data/processed/step1_candidate_cls_test_set",
        train_ratio=1.0,
        seed=42,
        include_context_sentence=True,
        include_speaker_prefix=False,
        duplicate_positive_train=0,
        min_chunk_words=1,
        heuristic_min_chunk_words=3,
        max_chunk_words=40,
        include_gold_source_quotes=True,
        include_multi_sentence_windows=True,
        max_sentence_window_size=1,
        allow_cross_speaker_gold_quotes=True,
        filter_low_value_fragments=True,
        require_requirement_like_non_gold=True,
        split_comma_items=True,
        min_comma_item_words=2,
        split_colon_items=True,
        min_colon_item_words=2,
        filter_context_leadins=True,
        enable_atomic_clause_splitting=True,
        min_atomic_clause_words=2,
        drop_multi_gold_heuristics=True,
        max_distinct_golds_per_heuristic_positive=1,
    )
