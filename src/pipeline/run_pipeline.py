from datetime import datetime
import sys
import json
import re
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
)
from peft import PeftModel

# THIS_DIR = Path(__file__).resolve().parent
# PROJECT_ROOT = THIS_DIR.parents[1]

# sys.path.insert(0, str(PROJECT_ROOT / "src" / "data_prep"))

def get_project_root():
    try:
        return Path(__file__).resolve().parents[2]
    except NameError:
        cwd = Path.cwd()

        if cwd.name == "pipeline" and cwd.parent.name == "src":
            return cwd.parents[1]

        return cwd

PROJECT_ROOT = get_project_root()

sys.path.insert(0, str(PROJECT_ROOT / "src" / "data_prep"))

from build_step1_dataset_refactored import build_step1_inputs_from_transcript
from build_step2_dataset_with_hardcases import make_step2_input
from build_step3_dataset_NLREQ import make_step3_input, find_context_sentence, build_context_window



STEP1_MODEL_DIR = PROJECT_ROOT / "models" / "step1_candidate_cls_v3data"
STEP2_MODEL_NAME = "google/flan-t5-base"
STEP2_LORA_DIR = PROJECT_ROOT / "models" / "step2_rewrite_v2data"
# STEP2_MODEL_NAME = "google/t5-v1_1-base"
# STEP2_LORA_DIR = PROJECT_ROOT / "models" / "step2_rewrite_v1_1"
STEP3_MODEL_DIR = PROJECT_ROOT / "models" / "step3_type_cls"

MAX_STEP1_LENGTH = 384
MAX_STEP2_INPUT_LENGTH = 512

STEP1_THRESHOLD = 0.40
STEP1_TOP_K = 10
STEP1_MIN_CHUNK_WORDS = 1
STEP1_MAX_CHUNK_WORDS = 40

STEP2_GENERATION_KWARGS = {
    "max_new_tokens": 96,
    "min_new_tokens": 5,
    "num_beams": 1,
    "do_sample": False,
    "early_stopping": True,
}

DEDUP_THRESHOLD = 0.80

timestamp = datetime.now().strftime("%Y%m%d_%H%M")
REPORTS_DIR = PROJECT_ROOT / "reports" / "pipeline" / timestamp


def ensure_reports_dir() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return REPORTS_DIR


def save_json(data: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_text(text: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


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


def make_candidate_chunks(sentence: str) -> List[str]:
    sentence = normalize_text(sentence)
    if not sentence:
        return []

    candidates = set()
    candidates.add(sentence)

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

        for item in re.split(r",", right):
            item = normalize_text(item)
            if item:
                candidates.add(item)

    comma_parts = [normalize_text(x) for x in sentence.split(",")]
    for part in comma_parts:
        if part:
            candidates.add(part)

    shallow_parts = []
    for part in list(candidates):
        if len(part.split()) <= 12:
            shallow_parts.extend(re.split(r"\b(?:and|or)\b", part))
    for part in shallow_parts:
        part = normalize_text(part)
        if part:
            candidates.add(part)

    cleaned = []
    seen = set()
    for c in candidates:
        c = normalize_text(c.strip(" ,.;:-"))
        if not c:
            continue
        if c.lower() in seen:
            continue
        seen.add(c.lower())
        cleaned.append(c)

    return cleaned


def tokenize_for_overlap(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)?", normalize_text(text).lower())


def jaccard_similarity(a: str, b: str) -> float:
    ta = set(tokenize_for_overlap(a))
    tb = set(tokenize_for_overlap(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)

STOPWORDS = {
    "the", "system", "shall", "be", "to", "of", "and", "or",
    "a", "an", "in", "on", "for", "with", "by", "is", "are"
}

def deduplicate_requirements(
    requirements: List[Dict[str, Any]],
    jaccard_threshold: float = 0.8,
    containment_threshold: float = 0.9,
    min_overlap_gate: float = 0.5,
) -> List[Dict[str, Any]]:

    def tokenize(text):
        tokens = set(tokenize_for_overlap(text))
        return {t for t in tokens if t not in STOPWORDS}

    def is_contained(a_tokens, b_tokens):
        if not a_tokens:
            return False
        overlap = len(a_tokens & b_tokens) / len(a_tokens)
        return overlap >= containment_threshold

    def have_different_core(a_tokens, b_tokens):
        shared = a_tokens & b_tokens
        return len(shared) < 2

    def length_score(desc):
        return min(len(desc.split()), 20)

    requirements = sorted(
        requirements,
        key=lambda x: (
            x.get("step1_requirement_prob", 0.0),
            length_score(x.get("description", ""))
        ),
        reverse=True
    )

    kept = []

    for req in requirements:
        desc = req["description"]
        tokens = tokenize(desc)

        is_duplicate = False
        to_replace = None

        for existing in kept:
            existing_desc = existing["description"]
            existing_tokens = tokenize(existing_desc)

            quick_overlap = len(tokens & existing_tokens) / max(len(tokens), 1)
            if quick_overlap < min_overlap_gate:
                continue

            jacc = len(tokens & existing_tokens) / max(len(tokens | existing_tokens), 1)

            if jacc >= jaccard_threshold:
                if not have_different_core(tokens, existing_tokens):
                    is_duplicate = True
                    break
                else:
                    continue

            if is_contained(tokens, existing_tokens):
                is_duplicate = True
                break

            if is_contained(existing_tokens, tokens):
                to_replace = existing
                break

        if not is_duplicate:
            if to_replace:
                kept.remove(to_replace)
            kept.append(req)

    return kept


def build_context_window(sentence: str, transcript: str) -> str:
    sentences = split_sentences(transcript)

    for i, s in enumerate(sentences):
        if sentence in s or s in sentence:
            prev_s = sentences[i - 1] if i > 0 else ""
            next_s = sentences[i + 1] if i < len(sentences) - 1 else ""
            return " ".join([prev_s, s, next_s]).strip()

    return sentence


# STEP 1

STEP1_LABEL2ID = {"not_requirement": 0, "requirement": 1}
STEP1_ID2LABEL = {v: k for k, v in STEP1_LABEL2ID.items()}


def make_step1_text(candidate: str, context_sentence: str, include_speaker_prefix: bool = False, speaker: str = "") -> str:
    text = f"Candidate: {candidate}\nContext: {context_sentence}"
    if include_speaker_prefix and speaker:
        text = f"Speaker: {speaker}\n{text}"
    return text


def deduplicate_step1_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for c in candidates:
        key = (
            normalize_text(c["candidate"]).lower(),
            normalize_text(c["context"]).lower(),
        )
        if key not in best or c["step1_requirement_prob"] > best[key]["step1_requirement_prob"]:
            best[key] = c

    return list(best.values())


def predict_step1_candidates(
    transcript: str,
    model,
    tokenizer,
    device: str,
    max_length: int = MAX_STEP1_LENGTH,
    threshold: float = STEP1_THRESHOLD,
    top_k: int = STEP1_TOP_K,
    include_speaker_prefix: bool = False,
) -> List[Dict[str, Any]]:

    transcript = normalize_text(transcript)

    inputs = build_step1_inputs_from_transcript(
        transcript=transcript,
        quotes=[],
        include_context_sentence=True,
        include_speaker_prefix=include_speaker_prefix,
        min_chunk_words=1,
        max_chunk_words=40,
        include_multi_sentence_windows=True,
        max_sentence_window_size=1,
        heuristic_min_chunk_words=3,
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

    all_candidates = []

    for item in inputs:
        model_input = item["text"]

        encoded = tokenizer(
            model_input,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(device)

        with torch.no_grad():
            outputs = model(**encoded)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()
            pred_id = int(torch.argmax(outputs.logits, dim=-1).item())

        requirement_prob = float(probs[STEP1_LABEL2ID["requirement"]])
        pred_label = STEP1_ID2LABEL[pred_id]

        all_candidates.append({
            "speaker": item["speaker"],
            "candidate": item["candidate"],
            "context": item["context"],
            "step1_model_input": model_input,
            "step1_pred_label": pred_label,
            "step1_requirement_prob": requirement_prob,
        })

    all_candidates = deduplicate_step1_candidates(all_candidates)
    all_candidates.sort(key=lambda x: x["step1_requirement_prob"], reverse=True)

    filtered = [c for c in all_candidates if c["step1_requirement_prob"] >= threshold]
    return filtered[:top_k]



# STEP 2

def generate_step2_description(
    candidate: str,
    context: str,
    transcript: str,
    model,
    tokenizer,
    device: str,
    include_source_quote: bool,
    include_context: bool,
    include_full_transcript: bool
) -> Tuple[str, str, str]:
    context_window = build_context_window(context, transcript)

    input_text = make_step2_input(
        source_quote=candidate,
        context_window=context_window,
        transcript=transcript,
        include_source_quote=include_source_quote,
        include_context=include_context,
        include_full_transcript=include_full_transcript
    )

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_STEP2_INPUT_LENGTH
    ).to(device)

    with torch.no_grad():
        gen_ids = model.generate(**inputs, **STEP2_GENERATION_KWARGS)

    pred_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
    lines = pred_text.splitlines()
    description = lines[0].strip() if lines else ""

    return description, input_text, context_window



# STEP 3

STEP3_LABEL2ID = {"functional": 0, "non-functional": 1}
STEP3_ID2LABEL = {v: k for k, v in STEP3_LABEL2ID.items()}

def predict_step3_type(
    description: str,
    context_sentence: str,
    candidate: str,
    transcript: str,
    model,
    tokenizer,
    device: str,
    include_description: bool = True,
    include_source_quote: bool = False,
    include_context: bool = False,
    include_full_transcript: bool = False,
) -> Tuple[str, float, str]:
    context_window = ""
    if include_context:
        matched_sentence = find_context_sentence(transcript, candidate)
        context_window = build_context_window(matched_sentence, transcript)

    text = make_step3_input(
        description=description,
        source_quote=candidate,
        context_window=context_window,
        transcript=transcript,
        include_description=include_description,
        include_source_quote=include_source_quote,
        include_context=include_context,
        include_full_transcript=include_full_transcript,
    )

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_STEP1_LENGTH,
    ).to(device)

    with torch.no_grad():
        outputs = model(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()
        pred_id = int(torch.argmax(outputs.logits, dim=-1).item())

    pred_label = STEP3_ID2LABEL[pred_id]
    pred_prob = float(probs[pred_id])

    return pred_label, pred_prob, text



def load_step1():
    tokenizer = AutoTokenizer.from_pretrained(STEP1_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(STEP1_MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return model, tokenizer, device


def load_step2():
    tokenizer = AutoTokenizer.from_pretrained(STEP2_LORA_DIR)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(STEP2_MODEL_NAME)
    model = PeftModel.from_pretrained(base_model, STEP2_LORA_DIR)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return model, tokenizer, device


def load_step3():
    tokenizer = AutoTokenizer.from_pretrained(STEP3_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(STEP3_MODEL_DIR)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return model, tokenizer, device


def save_debug_reports(
    transcript: str,
    candidates: List[Dict[str, Any]],
    step2_debug_rows: List[Dict[str, Any]],
    step3_debug_rows: List[Dict[str, Any]],
    result: Dict[str, Any],
):
    report_dir = ensure_reports_dir()

    save_json(
        {
            "transcript": transcript,
            "num_candidates_after_step1_filter": len(candidates),
            "candidates": candidates,
        },
        report_dir / "step1_inputs.json"
    )

    save_json(
        {
            "transcript": transcript,
            "num_step2_inputs": len(step2_debug_rows),
            "rows": step2_debug_rows,
        },
        report_dir / "step2_inputs.json"
    )

    save_json(
        {
            "transcript": transcript,
            "num_step3_inputs": len(step3_debug_rows),
            "rows": step3_debug_rows,
        },
        report_dir / "step3_inputs.json"
    )

    save_json(result, report_dir / "pipeline_output.json")

    summary_lines = []
    summary_lines.append("=" * 80)
    summary_lines.append("PIPELINE DEBUG SUMMARY")
    summary_lines.append("=" * 80)
    summary_lines.append("")
    summary_lines.append("TRANSCRIPT:")
    summary_lines.append(transcript.strip())
    summary_lines.append("")

    summary_lines.append("=" * 80)
    summary_lines.append("STEP 1 INPUTS")
    summary_lines.append("=" * 80)
    for i, c in enumerate(candidates, start=1):
        summary_lines.append(f"[{i}]")
        summary_lines.append(f"speaker: {c['speaker']}")
        summary_lines.append(f"candidate: {c['candidate']}")
        summary_lines.append(f"context: {c['context']}")
        summary_lines.append(f"step1_model_input:\n{c['step1_model_input']}")
        summary_lines.append(f"pred_label: {c['step1_pred_label']}")
        summary_lines.append(f"requirement_prob: {c['step1_requirement_prob']:.6f}")
        summary_lines.append("")

    summary_lines.append("=" * 80)
    summary_lines.append("STEP 2 INPUTS")
    summary_lines.append("=" * 80)
    for i, row in enumerate(step2_debug_rows, start=1):
        summary_lines.append(f"[{i}]")
        summary_lines.append(f"candidate: {row['candidate']}")
        summary_lines.append(f"context_sentence: {row['context_sentence']}")
        summary_lines.append(f"context_window: {row['context_window']}")
        summary_lines.append(f"step2_input:\n{row['step2_input']}")
        summary_lines.append(f"step2_output: {row['step2_output']}")
        summary_lines.append("")

    summary_lines.append("=" * 80)
    summary_lines.append("STEP 3 INPUTS")
    summary_lines.append("=" * 80)
    for i, row in enumerate(step3_debug_rows, start=1):
        summary_lines.append(f"[{i}]")
        summary_lines.append(f"description: {row['description']}")
        summary_lines.append(f"candidate: {row['candidate']}")
        summary_lines.append(f"context_sentence: {row['context_sentence']}")
        summary_lines.append(f"step3_input:\n{row['step3_input']}")
        summary_lines.append(f"step3_output_type: {row['step3_output_type']}")
        summary_lines.append(f"step3_output_prob: {row['step3_output_prob']:.6f}")
        summary_lines.append("")

    save_text("\n".join(summary_lines), report_dir / "pipeline_debug_summary.txt")



def run_pipeline(
    transcript: str,
    step1_threshold: float = STEP1_THRESHOLD,
    step1_top_k: int = STEP1_TOP_K,
    step2_include_source_quote: bool = True,
    step2_include_context: bool = False,
    step2_include_full_transcript: bool = True,
    step3_include_description: bool = True,
    step3_include_source_quote: bool = False,
    step3_include_context: bool = False,
    step3_include_full_transcript: bool = False,
    write_reports: bool = True,
) -> Dict[str, Any]:
    step1_model, step1_tokenizer, step1_device = load_step1()
    step2_model, step2_tokenizer, step2_device = load_step2()
    step3_model, step3_tokenizer, step3_device = load_step3()

    candidates = predict_step1_candidates(
        transcript=transcript,
        model=step1_model,
        tokenizer=step1_tokenizer,
        device=step1_device,
        threshold=step1_threshold,
        top_k=step1_top_k,
    )

    step2_debug_rows = []
    step3_debug_rows = []

    requirements = []
    for cand in candidates:
        description, step2_input_text, context_window = generate_step2_description(
            candidate=cand["candidate"],
            context=cand["context"],
            transcript=transcript,
            model=step2_model,
            tokenizer=step2_tokenizer,
            device=step2_device,
            include_source_quote=step2_include_source_quote,
            include_context=step2_include_context,
            include_full_transcript=step2_include_full_transcript,
        )

        step2_debug_rows.append({
            "speaker": cand["speaker"],
            "candidate": cand["candidate"],
            "context_sentence": cand["context"],
            "context_window": context_window,
            "step2_input": step2_input_text,
            "step2_output": description,
            "step1_requirement_prob": cand["step1_requirement_prob"],
        })

        if not description:
            continue

        req_type, type_prob, step3_input_text = predict_step3_type(
            description=description,
            context_sentence=cand["context"],
            candidate=cand["candidate"],
            transcript=transcript,
            model=step3_model,
            tokenizer=step3_tokenizer,
            device=step3_device,
            include_description=step3_include_description,
            include_source_quote=step3_include_source_quote,
            include_context=step3_include_context,
            include_full_transcript=step3_include_full_transcript,
        )

        step3_debug_rows.append({
            "speaker": cand["speaker"],
            "candidate": cand["candidate"],
            "context_sentence": cand["context"],
            "description": description,
            "step3_input": step3_input_text,
            "step3_output_type": req_type,
            "step3_output_prob": type_prob,
        })

        requirements.append({
            "description": description,
            "type": req_type,
            "step1_requirement_prob": cand["step1_requirement_prob"],
            "step3_type_prob": type_prob,
            "evidence_candidate": cand["candidate"],
            "evidence_context": cand["context"],
            "speaker": cand["speaker"],
        })

    requirements = deduplicate_requirements(requirements)

    result = {
        "candidates": candidates,
        "requirements": requirements,
    }

    if write_reports:
        save_debug_reports(
            transcript=transcript,
            candidates=candidates,
            step2_debug_rows=step2_debug_rows,
            step3_debug_rows=step3_debug_rows,
            result=result,
        )

    return result



def print_pipeline_result(result: Dict[str, Any]):
    print("=" * 80)
    print("STEP 1 CANDIDATES")
    print("=" * 80)
    if not result["candidates"]:
        print("No candidates found.")
    else:
        for i, c in enumerate(result["candidates"], start=1):
            print(f"[{i}] prob={c['step1_requirement_prob']:.4f}")
            print(f"    candidate: {c['candidate']}")
            print(f"    context:   {c['context']}")
            print()

    print("=" * 80)
    print("FINAL REQUIREMENTS")
    print("=" * 80)
    if not result["requirements"]:
        print("No requirements produced.")
    else:
        for i, r in enumerate(result["requirements"], start=1):
            print(f"[{i}]")
            print(f"    description: {r['description']}")
            print(f"    type:        {r['type']}")
            print(f"    step1_prob:  {r['step1_requirement_prob']:.4f}")
            print(f"    step3_prob:  {r['step3_type_prob']:.4f}")
            print(f"    evidence:    {r['evidence_candidate']}")
            print(f"    context:     {r['evidence_context']}")
            print()


def save_pipeline_result(result: Dict[str, Any], out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)



def main():
    transcript = """
Analyst: Okay. How do you want the tool to handle notifications?
Stakeholder: Minimal by default, but configurable. I want pings for mentions and review requests, not for every status change.

Analyst: Understood. Reliability and trust—what would make you trust the system?
Stakeholder: Stability and auditability. If the CRM crashes mid-reply and I lose a draft, I'll stop using it and go back to Gmail.
"""

    result = run_pipeline(
        transcript=transcript,
        step1_threshold=0.4,
        step1_top_k=10,
        step2_include_source_quote=True,
        step2_include_context=False,
        step2_include_full_transcript=True,
        step3_include_description=True,
        step3_include_source_quote=False,
        step3_include_context=False,
        step3_include_full_transcript=False,
        write_reports=True,
    )

    print_pipeline_result(result)
    save_pipeline_result(result, "pipeline_output.json")
    print("Saved pipeline output to pipeline_output.json")
    print(f"Saved debug reports to: {REPORTS_DIR}")


if __name__ == "__main__":
    main()