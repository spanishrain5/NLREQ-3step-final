from datetime import datetime
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple
from rouge_score import rouge_scorer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]

from run_pipeline import run_pipeline


def get_project_root():
    try:
        return Path(__file__).resolve().parents[2]
    except NameError:
        cwd = Path.cwd()

        if cwd.name == "pipeline" and cwd.parent.name == "src":
            return cwd.parents[1]

        return cwd

PROJECT_ROOT = get_project_root()

# LS_EXPORT_PATH = PROJECT_ROOT / "data" / "raw" / "export_v2_1144lb_normalized.json"
LS_EXPORT_PATH = PROJECT_ROOT / "data" / "raw" / "export_test_set_205lb.json"
TRAIN_RATIO = 0.7
SEED = 42

REPORT_DIR = PROJECT_ROOT / "reports" / "pipeline" / "test_set"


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


_token_re = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)?", re.UNICODE)


def tokenize_text(s: str) -> List[str]:
    return [t.lower() for t in _token_re.findall(normalize_text(s))]


def jaccard_similarity(a: str, b: str) -> float:
    ta = set(tokenize_text(a))
    tb = set(tokenize_text(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def prf1_token_overlap(pred: str, gold: str) -> Tuple[float, float, float]:
    pred_tokens = tokenize_text(pred)
    gold_tokens = tokenize_text(gold)

    if not pred_tokens and not gold_tokens:
        return 1.0, 1.0, 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0, 0.0, 0.0

    pred_counts = {}
    for t in pred_tokens:
        pred_counts[t] = pred_counts.get(t, 0) + 1

    gold_counts = {}
    for t in gold_tokens:
        gold_counts[t] = gold_counts.get(t, 0) + 1

    overlap = 0
    for t, c in pred_counts.items():
        if t in gold_counts:
            overlap += min(c, gold_counts[t])

    precision = overlap / len(pred_tokens) if pred_tokens else 0.0
    recall = overlap / len(gold_tokens) if gold_tokens else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def count_requirement_types(reqs: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {
        "functional": 0,
        "non-functional": 0,
    }
    for req in reqs:
        rtype = normalize_text(req.get("type", "")).lower()
        if rtype == "functional":
            counts["functional"] += 1
        elif rtype == "non-functional":
            counts["non-functional"] += 1
    return counts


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


def match_score(pred_req: Dict[str, Any], gold_req: Dict[str, Any]) -> float:
    desc_sim = jaccard_similarity(pred_req["description"], gold_req["description"])

    return desc_sim


def greedy_match(pred_reqs: List[Dict[str, Any]], gold_reqs: List[Dict[str, Any]], threshold: float = 0.40):
    pairs = []
    for i, p in enumerate(pred_reqs):
        for j, g in enumerate(gold_reqs):
            pairs.append((i, j, match_score(p, g)))

    pairs.sort(key=lambda x: x[2], reverse=True)

    used_pred = set()
    used_gold = set()
    matches = []

    for i, j, s in pairs:
        if s < threshold:
            break
        if i in used_pred or j in used_gold:
            continue
        used_pred.add(i)
        used_gold.add(j)
        matches.append((i, j, s))

    return matches


def ensure_report_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def compute_summary_metrics(
    eval_tasks: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    total_gold = 0
    total_pred = 0
    total_matched = 0
    # matched_type_correct = 0

    total_gold_functional = 0
    total_gold_nonfunctional = 0
    total_pred_functional = 0
    total_pred_nonfunctional = 0

    desc_ps = []
    desc_rs = []
    desc_f1s = []

    per_example_rows = []

    info_ps = []
    info_rs = []
    info_f1s = []
    
    detection_recalls = []
    duplication_ratios = []

    type_macro_f1s = []
    type_precision_functional = []
    type_recall_functional = []
    type_f1_functional = []
    type_precision_nonfunctional = []
    type_recall_nonfunctional = []
    type_f1_nonfunctional = []

    type_macro_f1_matched = []
    type_f1_functional_matched = []
    type_f1_nonfunctional_matched = []
    
    type_macro_f1_full = []
    type_f1_functional_full = []
    type_f1_nonfunctional_full = []

    for task_idx, task in enumerate(eval_tasks):
        transcript, gold_reqs = _parse_requirements_from_task(task)
        if not transcript:
            continue

        pipeline_result = run_pipeline(transcript)
        pred_reqs = pipeline_result["requirements"]

        info_p, info_r, info_f1 = compute_information_level_prf(pred_reqs, gold_reqs)
        info_ps.append(info_p)
        info_rs.append(info_r)
        info_f1s.append(info_f1)
        
        det_rec = compute_detection_recall(pred_reqs, gold_reqs)
        detection_recalls.append(det_rec)
        
        duplication_ratios.append(compute_duplication_ratio(pred_reqs))

        matches = greedy_match(pred_reqs, gold_reqs, threshold=0.40)

        prec_m, rec_m, f1_m, macro_m = compute_type_f1(matches, pred_reqs, gold_reqs)

        prec_f, rec_f, f1_f, macro_f = compute_type_f1_full(pred_reqs, gold_reqs, matches)

        prec_c, rec_c, f1_c, macro_f1 = compute_type_f1_full(pred_reqs, gold_reqs, matches)

        

        type_macro_f1s.append(macro_f1)
        type_precision_functional.append(prec_c["functional"])
        type_recall_functional.append(rec_c["functional"])
        type_f1_functional.append(f1_c["functional"])
        type_precision_nonfunctional.append(prec_c["non-functional"])
        type_recall_nonfunctional.append(rec_c["non-functional"])
        type_f1_nonfunctional.append(f1_c["non-functional"])

        type_macro_f1_matched.append(macro_m)
        type_f1_functional_matched.append(f1_m["functional"])
        type_f1_nonfunctional_matched.append(f1_m["non-functional"])
        
        type_macro_f1_full.append(macro_f)
        type_f1_functional_full.append(f1_f["functional"])
        type_f1_nonfunctional_full.append(f1_f["non-functional"])

        gold_type_counts = count_requirement_types(gold_reqs)
        pred_type_counts = count_requirement_types(pred_reqs)

        total_gold += len(gold_reqs)
        total_pred += len(pred_reqs)
        total_matched += len(matches)

        total_gold_functional += gold_type_counts["functional"]
        total_gold_nonfunctional += gold_type_counts["non-functional"]
        total_pred_functional += pred_type_counts["functional"]
        total_pred_nonfunctional += pred_type_counts["non-functional"]

        example_type_correct = 0
        example_desc_ps = []
        example_desc_rs = []
        example_desc_f1s = []

        for pred_idx, gold_idx, score in matches:
            pred_req = pred_reqs[pred_idx]
            gold_req = gold_reqs[gold_idx]

            # if pred_req["type"] == gold_req["type"]:
            #     matched_type_correct += 1
            #     example_type_correct += 1

            p, r, f1_score = rouge_l_prf(
                pred_req["description"],
                gold_req["description"]
            )
            
            desc_ps.append(p)
            desc_rs.append(r)
            desc_f1s.append(f1_score)

            example_desc_ps.append(p)
            example_desc_rs.append(r)
            example_desc_f1s.append(f1_score)

        ex_precision = len(matches) / len(pred_reqs) if pred_reqs else 0.0
        ex_recall = len(matches) / len(gold_reqs) if gold_reqs else 0.0
        ex_f1 = (2 * ex_precision * ex_recall / (ex_precision + ex_recall)) if (ex_precision + ex_recall) else 0.0

        # ex_type_acc = example_type_correct / len(matches) if matches else 0.0
        ex_desc_p = sum(example_desc_ps) / len(example_desc_ps) if example_desc_ps else 0.0
        ex_desc_r = sum(example_desc_rs) / len(example_desc_rs) if example_desc_rs else 0.0
        ex_desc_f1 = sum(example_desc_f1s) / len(example_desc_f1s) if example_desc_f1s else 0.0

        per_example_rows.append({
            "task_idx": task_idx,
            "transcript": transcript,
            "gold_reqs": gold_reqs,
            "pred_reqs": pred_reqs,
            "matches": matches,
            "gold_count": len(gold_reqs),
            "pred_count": len(pred_reqs),
            "gold_functional": gold_type_counts["functional"],
            "gold_nonfunctional": gold_type_counts["non-functional"],
            "pred_functional": pred_type_counts["functional"],
            "pred_nonfunctional": pred_type_counts["non-functional"],
            "matched": len(matches),
            "precision": ex_precision,
            "recall": ex_recall,
            "f1": ex_f1,
            # "type_acc": ex_type_acc,
            "type_macro_f1": macro_f1,
            "type_precision_functional": prec_c["functional"],
            "type_recall_functional": rec_c["functional"],
            "type_f1_functional": f1_c["functional"],
            "type_precision_nonfunctional": prec_c["non-functional"],
            "type_recall_nonfunctional": rec_c["non-functional"],
            "type_f1_nonfunctional": f1_c["non-functional"],
            "type_macro_f1_matched": macro_m,
            "type_f1_functional_matched": f1_m["functional"],
            "type_f1_nonfunctional_matched": f1_m["non-functional"], 
            "type_macro_f1_full": macro_f,
            "type_f1_functional_full": f1_f["functional"],
            "type_f1_nonfunctional_full": f1_f["non-functional"],
            "desc_p": ex_desc_p,
            "desc_r": ex_desc_r,
            "desc_f1": ex_desc_f1,
            "info_p": info_p,
            "info_r": info_r,
            "info_f1": info_f1,
            "detection_recall": det_rec,
            "duplication_ratio": duplication_ratios[-1],
        })

    precision = total_matched / total_pred if total_pred else 0.0
    recall = total_matched / total_gold if total_gold else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # type_acc = matched_type_correct / total_matched if total_matched else 0.0
    avg_desc_p = sum(desc_ps) / len(desc_ps) if desc_ps else 0.0
    avg_desc_r = sum(desc_rs) / len(desc_rs) if desc_rs else 0.0
    avg_desc_f1 = sum(desc_f1s) / len(desc_f1s) if desc_f1s else 0.0

    eval_count = len(per_example_rows)
    avg_pred_count = total_pred / eval_count if eval_count else 0.0
    avg_gold_count = total_gold / eval_count if eval_count else 0.0

    gold_total_types = total_gold_functional + total_gold_nonfunctional
    pred_total_types = total_pred_functional + total_pred_nonfunctional

    gold_functional_ratio = (total_gold_functional / gold_total_types) if gold_total_types else 0.0
    gold_nonfunctional_ratio = (total_gold_nonfunctional / gold_total_types) if gold_total_types else 0.0
    pred_functional_ratio = (total_pred_functional / pred_total_types) if pred_total_types else 0.0
    pred_nonfunctional_ratio = (total_pred_nonfunctional / pred_total_types) if pred_total_types else 0.0

    avg_info_p = sum(info_ps) / len(info_ps) if info_ps else 0.0
    avg_info_r = sum(info_rs) / len(info_rs) if info_rs else 0.0
    avg_info_f1 = sum(info_f1s) / len(info_f1s) if info_f1s else 0.0
    
    avg_detection_recall = sum(detection_recalls) / len(detection_recalls) if detection_recalls else 0.0
    avg_duplication_ratio = sum(duplication_ratios) / len(duplication_ratios) if duplication_ratios else 0.0
    
    summary = {
        "total_eval_tasks": eval_count,
        "total_gold_requirements": total_gold,
        "total_gold_functional": total_gold_functional,
        "total_gold_nonfunctional": total_gold_nonfunctional,
        "gold_functional_ratio": gold_functional_ratio,
        "gold_nonfunctional_ratio": gold_nonfunctional_ratio,
        "total_predicted_requirements": total_pred,
        "total_pred_functional": total_pred_functional,
        "total_pred_nonfunctional": total_pred_nonfunctional,
        "pred_functional_ratio": pred_functional_ratio,
        "pred_nonfunctional_ratio": pred_nonfunctional_ratio,
        "total_matched_requirements": total_matched,
        "requirement_precision": precision,
        "requirement_recall": recall,
        "requirement_f1": f1,
        # "type_accuracy_on_matched": type_acc,
        "type_macro_f1": sum(type_macro_f1s) / len(type_macro_f1s) if type_macro_f1s else 0.0,
        "type_precision_functional": sum(type_precision_functional) / len(type_precision_functional) if type_precision_functional else 0.0,
        "type_recall_functional": sum(type_recall_functional) / len(type_recall_functional) if type_recall_functional else 0.0,
        "type_f1_functional": sum(type_f1_functional) / len(type_f1_functional) if type_f1_functional else 0.0,
        "type_precision_nonfunctional": sum(type_precision_nonfunctional) / len(type_precision_nonfunctional) if type_precision_nonfunctional else 0.0,
        "type_recall_nonfunctional": sum(type_recall_nonfunctional) / len(type_recall_nonfunctional) if type_recall_nonfunctional else 0.0,
        "type_f1_nonfunctional": sum(type_f1_nonfunctional) / len(type_f1_nonfunctional) if type_f1_nonfunctional else 0.0,
        # matched
        "type_macro_f1_matched": sum(type_macro_f1_matched) / len(type_macro_f1_matched) if type_macro_f1_matched else 0.0,
        "type_f1_functional_matched": sum(type_f1_functional_matched) / len(type_f1_functional_matched) if type_f1_functional_matched else 0.0,
        "type_f1_nonfunctional_matched": sum(type_f1_nonfunctional_matched) / len(type_f1_nonfunctional_matched) if type_f1_nonfunctional_matched else 0.0,    
        # full
        "type_macro_f1_full": sum(type_macro_f1_full) / len(type_macro_f1_full) if type_macro_f1_full else 0.0,
        "type_f1_functional_full": sum(type_f1_functional_full) / len(type_f1_functional_full) if type_f1_functional_full else 0.0,
        "type_f1_nonfunctional_full": sum(type_f1_nonfunctional_full) / len(type_f1_nonfunctional_full) if type_f1_nonfunctional_full else 0.0,
        "avg_desc_rougeL_p": avg_desc_p,
        "avg_desc_rougeL_r": avg_desc_r,
        "avg_desc_rougeL_f1": avg_desc_f1,
        "avg_pred_count": avg_pred_count,
        "avg_gold_count": avg_gold_count,
        "possible_type_collapse": (total_pred > 0 and (total_pred_functional == 0 or total_pred_nonfunctional == 0)),
        "info_p": avg_info_p,
        "info_r": avg_info_r,
        "info_f1": avg_info_f1,
        "detection_recall": avg_detection_recall,
        "duplication_ratio": avg_duplication_ratio,
    }

    return per_example_rows, summary

def compute_type_f1(matches, pred_reqs, gold_reqs):
    classes = ["functional", "non-functional"]

    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}

    y_true = []
    y_pred = []

    for pred_idx, gold_idx, _ in matches:
        y_pred.append(pred_reqs[pred_idx]["type"])
        y_true.append(gold_reqs[gold_idx]["type"])

    for c in classes:
        for yt, yp in zip(y_true, y_pred):
            if yp == c and yt == c:
                tp[c] += 1
            elif yp == c and yt != c:
                fp[c] += 1
            elif yp != c and yt == c:
                fn[c] += 1

    precision = {}
    recall = {}
    f1 = {}

    for c in classes:
        p = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        r = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f = (2 * p * r / (p + r)) if (p + r) else 0.0

        precision[c] = p
        recall[c] = r
        f1[c] = f

    macro_f1 = sum(f1.values()) / len(classes)

    return precision, recall, f1, macro_f1


def compute_information_level_prf(pred_reqs, gold_reqs):
    pred_text = " ".join([r["description"] for r in pred_reqs])
    gold_text = " ".join([r["description"] for r in gold_reqs])
    return prf1_token_overlap(pred_text, gold_text)


def compute_detection_recall(pred_reqs, gold_reqs, threshold=0.3):
    """
    For each gold requirement, check if ANY prediction overlaps it.
    """
    matched_gold = 0

    for g in gold_reqs:
        best = 0.0
        for p in pred_reqs:
            sim = jaccard_similarity(p["description"], g["description"])
            if sim > best:
                best = sim

        if best >= threshold:
            matched_gold += 1

    return matched_gold / len(gold_reqs) if gold_reqs else 0.0


def compute_duplication_ratio(pred_reqs):
    if not pred_reqs:
        return 0.0
    unique = len(set([r["description"] for r in pred_reqs]))
    return 1 - (unique / len(pred_reqs))

def compute_type_f1_full(pred_reqs, gold_reqs, matches):
    classes = ["functional", "non-functional"]

    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}

    matched_pred_indices = set()
    matched_gold_indices = set()

    for pred_idx, gold_idx, _ in matches:
        pred_type = pred_reqs[pred_idx]["type"]
        gold_type = gold_reqs[gold_idx]["type"]

        matched_pred_indices.add(pred_idx)
        matched_gold_indices.add(gold_idx)

        if pred_type == gold_type:
            tp[pred_type] += 1
        else:
            fp[pred_type] += 1
            fn[gold_type] += 1

    for i, pred in enumerate(pred_reqs):
        if i not in matched_pred_indices:
            fp[pred["type"]] += 1

    for i, gold in enumerate(gold_reqs):
        if i not in matched_gold_indices:
            fn[gold["type"]] += 1

    precision = {}
    recall = {}
    f1 = {}

    for c in classes:
        p = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        r = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f = (2 * p * r / (p + r)) if (p + r) else 0.0

        precision[c] = p
        recall[c] = r
        f1[c] = f

    macro_f1 = sum(f1.values()) / len(classes)

    return precision, recall, f1, macro_f1
    

_rouge_l_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

def rouge_l_prf(pred: str, gold: str) -> Tuple[float, float, float]:
    pred = normalize_text(pred or "")
    gold = normalize_text(gold or "")

    if not pred and not gold:
        return 1.0, 1.0, 1.0
    if not pred or not gold:
        return 0.0, 0.0, 0.0

    score = _rouge_l_scorer.score(gold, pred)["rougeL"]

    return score.precision, score.recall, score.fmeasure


def plot_confusion(
    preds,
    labels,
    output_dir,
    class_names,
    title,
    filename_prefix
):
    cm = confusion_matrix(labels, preds, labels=class_names)

    # RAW
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
    )
    plt.xlabel("Prognozuoti")
    plt.ylabel("Tikri")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_dir / f"{filename_prefix}_raw.png", dpi=300)
    plt.close()

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0
    )

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
    )
    plt.xlabel("Prognozuoti")
    plt.ylabel("Tikri")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_dir / f"{filename_prefix}_normalized.png", dpi=300)
    plt.close()

    print(f"Saved confusion matrices: {filename_prefix}")


def compute_global_full_type_f1(preds, labels):
    classes = ["functional", "non-functional"]

    if not preds or not labels:
        return {
            "precision": {c: 0.0 for c in classes},
            "recall": {c: 0.0 for c in classes},
            "f1": {c: 0.0 for c in classes},
            "support": {c: 0 for c in classes},
            "macro_f1": 0.0,
        }

    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        preds,
        labels=classes,
        zero_division=0
    )

    return {
        "precision": dict(zip(classes, precision)),
        "recall": dict(zip(classes, recall)),
        "f1": dict(zip(classes, f1)),
        "support": dict(zip(classes, support)),
        "macro_f1": sum(f1) / len(f1) if len(f1) else 0.0,
    }

def compute_global_type_metrics(preds, labels):
    classes = ["functional", "non-functional"]

    if not preds or not labels:
        return {
            "precision": {c: 0.0 for c in classes},
            "recall": {c: 0.0 for c in classes},
            "f1": {c: 0.0 for c in classes},
            "support": {c: 0 for c in classes},
            "macro_f1": 0.0,
        }

    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        preds,
        labels=classes,
        zero_division=0
    )

    return {
        "precision": dict(zip(classes, precision)),
        "recall": dict(zip(classes, recall)),
        "f1": dict(zip(classes, f1)),
        "support": dict(zip(classes, support)),
        "macro_f1": sum(f1) / len(f1) if len(f1) else 0.0,
    }



def main(): 

    eval_tasks = json.loads(Path(LS_EXPORT_PATH).read_text(encoding="utf-8"))

    ensure_report_dir(REPORT_DIR)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    run_dir = REPORT_DIR / timestamp
    ensure_report_dir(run_dir)
    report_path = run_dir / "pipeline_eval_report.txt"
    comparison_path = run_dir / "matched_unmatched_comparison.txt"

    per_example_rows, summary = compute_summary_metrics(eval_tasks)

    step3_matched_preds = []
    step3_matched_labels = []
    
    for row in per_example_rows:
        pred_reqs = row["pred_reqs"]
        gold_reqs = row["gold_reqs"]
        matches = row["matches"]
    
        for pred_idx, gold_idx, _ in matches:
            step3_matched_preds.append(pred_reqs[pred_idx]["type"])
            step3_matched_labels.append(gold_reqs[gold_idx]["type"])

    global_matched_type_metrics = compute_global_type_metrics(
        preds=step3_matched_preds,
        labels=step3_matched_labels
    )
    
    if step3_matched_preds and step3_matched_labels:
        plot_confusion(
            preds=step3_matched_preds,
            labels=step3_matched_labels,
            output_dir=run_dir,
            class_names=["functional", "non-functional"],
            title="III etapo klasifikavimas (sutampantys reikalavimai)",
            filename_prefix="step3_matched_confusion_matrix"
        )
    else:
        print("No matched Step 3 pairs; skipping matched confusion matrix.")

    step3_full_preds = []
    step3_full_labels = []
    
    for row in per_example_rows:
        pred_reqs = row["pred_reqs"]
        gold_reqs = row["gold_reqs"]
        matches = row["matches"]
    
        matched_pred_indices = set()
        matched_gold_indices = set()
    
        for pred_idx, gold_idx, _ in matches:
            pred_type = pred_reqs[pred_idx]["type"]
            gold_type = gold_reqs[gold_idx]["type"]
    
            step3_full_preds.append(pred_type)
            step3_full_labels.append(gold_type)
    
            matched_pred_indices.add(pred_idx)
            matched_gold_indices.add(gold_idx)
    
        for i, pred_req in enumerate(pred_reqs):
            if i not in matched_pred_indices:
                step3_full_preds.append(pred_req["type"])
                step3_full_labels.append("missing")
    
        for i, gold_req in enumerate(gold_reqs):
            if i not in matched_gold_indices:
                step3_full_preds.append("missing")
                step3_full_labels.append(gold_req["type"])

    global_full_type_metrics = compute_global_full_type_f1(
        preds=step3_full_preds,
        labels=step3_full_labels
    )

    if step3_full_preds and step3_full_labels:
        plot_confusion(
            preds=step3_full_preds,
            labels=step3_full_labels,
            output_dir=run_dir,
            class_names=["functional", "non-functional", "missing"],
            title="III etapo klasifikavimas (visa sistema)",
            filename_prefix="step3_full_pipeline_confusion_matrix"
        )
    else:
        print("No full-pipeline Step 3 labels; skipping full-pipeline confusion matrix.")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("PIPELINE EVALUATION REPORT\n")
        f.write("=" * 100 + "\n")
        f.write(f"Label Studio export: {LS_EXPORT_PATH}\n")
        f.write(f"Train ratio: {TRAIN_RATIO}\n")
        f.write(f"Seed: {SEED}\n")
        f.write(f"Eval tasks: {len(eval_tasks)}\n")
        f.write("=" * 100 + "\n\n")



        f.write("FOR TABLE\n")
        f.write(f"II etapo ROUGE-L: {summary['avg_desc_rougeL_f1'] * 100:.2f}%\n")
        f.write(f"F1, tik atitikčių, FR: {global_matched_type_metrics['f1']['functional'] * 100:.2f}%\n")
        f.write(f"F1, tik atitikčių, NFR: {global_matched_type_metrics['f1']['non-functional'] * 100:.2f}%\n")
        f.write(f"F1, visos sistemos, FR: {global_full_type_metrics['f1']['functional'] * 100:.2f}%\n")
        f.write(f"F1, visos sistemos, NFR: {global_full_type_metrics['f1']['non-functional'] * 100:.2f}%\n")
        f.write(f"Teksto vienetų lygio F1: {summary['info_f1'] * 100:.2f}%\n")
        
        
        

        f.write("SUMMARY\n")
        f.write("=" * 100 + "\n")
        f.write(f"Total eval tasks: {summary['total_eval_tasks']}\n")
        f.write(f"Total gold requirements: {summary['total_gold_requirements']}\n")
        f.write(f"  Gold functional: {summary['total_gold_functional']} ({summary['gold_functional_ratio']:.4f})\n")
        f.write(f"  Gold non-functional: {summary['total_gold_nonfunctional']} ({summary['gold_nonfunctional_ratio']:.4f})\n")
        f.write(f"Total predicted requirements: {summary['total_predicted_requirements']}\n")
        f.write(f"  Predicted functional: {summary['total_pred_functional']} ({summary['pred_functional_ratio']:.4f})\n")
        f.write(f"  Predicted non-functional: {summary['total_pred_nonfunctional']} ({summary['pred_nonfunctional_ratio']:.4f})\n")
        f.write(f"Total matched requirements: {summary['total_matched_requirements']}\n")
        f.write(f"Detection recall (span-level): {summary['detection_recall']:.4f}\n")

        f.write(
            f"INFORMATION-LEVEL token overlap - P: {summary['info_p']:.4f} | "
            f"R: {summary['info_r']:.4f} | F1: {summary['info_f1']:.4f}\n"
        )
        
        # f.write(f"Average duplication ratio: {summary['duplication_ratio']:.4f}\n")
        # f.write(f"Requirement-level precision: {summary['requirement_precision']:.4f}\n")
        # f.write(f"Requirement-level recall: {summary['requirement_recall']:.4f}\n")
        # f.write(f"Requirement-level F1: {summary['requirement_f1']:.4f}\n")
        # f.write(f"Type accuracy on matched requirements: {summary['type_accuracy_on_matched']:.4f}\n")

        f.write("Type classification (matched only)\n")
        f.write(f"  Macro F1: {summary['type_macro_f1_matched']:.4f}\n")
        f.write(f"  Functional F1: {summary['type_f1_functional_matched']:.4f}\n")
        f.write(f"  Non-functional F1: {summary['type_f1_nonfunctional_matched']:.4f}\n\n")
        
        f.write("Type classification (full pipeline)\n")
        f.write(f"  Macro F1: {summary['type_macro_f1_full']:.4f}\n")
        f.write(f"  Functional F1: {summary['type_f1_functional_full']:.4f}\n")
        f.write(f"  Non-functional F1: {summary['type_f1_nonfunctional_full']:.4f}\n")
        
        f.write(
            f"Description ROUGE-L avg - P: {summary['avg_desc_rougeL_p']:.4f} | "
            f"R: {summary['avg_desc_rougeL_r']:.4f} | F1: {summary['avg_desc_rougeL_f1']:.4f}\n"
        )
        f.write(f"Average predicted requirements per task: {summary['avg_pred_count']:.4f}\n")
        f.write(f"Average gold requirements per task: {summary['avg_gold_count']:.4f}\n")
        if summary["possible_type_collapse"]:
            f.write("WARNING: Possible type collapse detected: only one predicted requirement type is present.\n")
        f.write("\n")

        for row in per_example_rows:
            task_idx = row["task_idx"]
            gold_reqs = row["gold_reqs"]
            pred_reqs = row["pred_reqs"]
            matches = row["matches"]

            f.write("=" * 100 + "\n")
            f.write(f"Task {task_idx}\n")
            f.write("=" * 100 + "\n")
            f.write(f"Gold requirements: {row['gold_count']}\n")
            f.write(f"  Gold functional: {row['gold_functional']}\n")
            f.write(f"  Gold non-functional: {row['gold_nonfunctional']}\n")
            f.write(f"Predicted requirements: {row['pred_count']}\n")
            f.write(f"  Predicted functional: {row['pred_functional']}\n")
            f.write(f"  Predicted non-functional: {row['pred_nonfunctional']}\n")
            f.write(f"Matched requirements: {row['matched']}\n")
            f.write(f"Information-level P/R/F1: {row['info_p']:.4f} / {row['info_r']:.4f} / {row['info_f1']:.4f}\n")
            f.write(f"Detection recall: {row['detection_recall']:.4f}\n")
            f.write(f"Duplication ratio: {row['duplication_ratio']:.4f}\n\n")
            f.write(f"Requirement-level P/R/F1: {row['precision']:.4f} / {row['recall']:.4f} / {row['f1']:.4f}\n")
            # f.write(f"Type accuracy on matched: {row['type_acc']:.4f}\n")
            f.write("Type classification (matched only)\n")
            f.write(f"  Macro F1: {row['type_macro_f1_matched']:.4f}\n")
            f.write(f"  Functional F1: {row['type_f1_functional_matched']:.4f}\n")
            f.write(f"  Non-functional F1: {row['type_f1_nonfunctional_matched']:.4f}\n\n")
            
            f.write("Type classification (full pipeline)\n")
            f.write(f"  Macro F1: {row['type_macro_f1_full']:.4f}\n")
            f.write(f"  Functional F1: {row['type_f1_functional_full']:.4f}\n")
            f.write(f"  Non-functional F1: {row['type_f1_nonfunctional_full']:.4f}\n\n")

            f.write("PREDICTED REQUIREMENTS\n")
            for i, req in enumerate(pred_reqs, start=1):
                f.write(f"  [{i}] {req['description']} | type={req['type']} | evidence={req.get('evidence_candidate', '')}\n")
            f.write("\n")

            f.write("GOLD REQUIREMENTS\n")
            for i, req in enumerate(gold_reqs, start=1):
                f.write(f"  [{i}] {req['description']} | type={req['type']} | quote={req['source_quote']}\n")
            f.write("\n")

            f.write("MATCHES\n")
            if not matches:
                f.write("  No matches\n")
            else:
                for pred_idx, gold_idx, score in matches:
                    pred_req = pred_reqs[pred_idx]
                    gold_req = gold_reqs[gold_idx]
                    f.write(
                        f"  pred[{pred_idx}] <-> gold[{gold_idx}] "
                        f"| score={score:.4f} "
                        f"| pred_type={pred_req['type']} "
                        f"| gold_type={gold_req['type']}\n"
                    )
            f.write("\n")

    per_example_json_path = run_dir / "per_example_metrics.json"
    with open(per_example_json_path, "w", encoding="utf-8") as jf:
        json.dump(
            [
                {
                    k: v for k, v in row.items()
                    if k not in {"transcript", "gold_reqs", "pred_reqs", "matches"}
                }
                for row in per_example_rows
            ],
            jf,
            ensure_ascii=False,
            indent=2
        )


    with open(comparison_path, "w", encoding="utf-8") as cf:
        cf.write("MATCHED AND UNMATCHED REQUIREMENT COMPARISON\n")
        cf.write("=" * 100 + "\n\n")
    
        for row in per_example_rows:
            task_idx = row["task_idx"]
            gold_reqs = row["gold_reqs"]
            pred_reqs = row["pred_reqs"]
            matches = row["matches"]
    
            matched_pred_indices = {pred_idx for pred_idx, _, _ in matches}
            matched_gold_indices = {gold_idx for _, gold_idx, _ in matches}
    
            cf.write("=" * 100 + "\n")
            cf.write(f"Task {task_idx}\n")
            cf.write("=" * 100 + "\n\n")
    
            cf.write("MATCHED REQUIREMENTS\n")
            cf.write("-" * 100 + "\n\n")
    
            if not matches:
                cf.write("No matched requirements.\n\n")
            else:
                for match_no, (pred_idx, gold_idx, score) in enumerate(matches, start=1):
                    pred_req = pred_reqs[pred_idx]
                    gold_req = gold_reqs[gold_idx]
    
                    type_match = pred_req.get("type") == gold_req.get("type")
    
                    rouge_p, rouge_r, rouge_f1 = rouge_l_prf(
                        pred_req.get("description", ""),
                        gold_req.get("description", "")
                    )
    
                    cf.write(f"[Match {match_no}]\n")
                    cf.write(f"Match score: {score:.4f}\n")
                    cf.write(
                        f"Description ROUGE-L: P={rouge_p:.4f} | "
                        f"R={rouge_r:.4f} | F1={rouge_f1:.4f}\n"
                    )
                    cf.write(f"Type match: {'YES' if type_match else 'NO'}\n\n")
    
                    cf.write("GOLD\n")
                    cf.write(f"  Type: {gold_req.get('type', '')}\n")
                    cf.write(f"  Description: {gold_req.get('description', '')}\n")
                    cf.write(f"  Source quote: {gold_req.get('source_quote', '')}\n\n")
    
                    cf.write("PREDICTED\n")
                    cf.write(f"  Type: {pred_req.get('type', '')}\n")
                    cf.write(f"  Description: {pred_req.get('description', '')}\n")
                    cf.write(f"  Evidence: {pred_req.get('evidence_candidate', '')}\n")
                    cf.write(f"  Context: {pred_req.get('evidence_context', '')}\n\n")
    
                    cf.write("-" * 100 + "\n\n")
    
            cf.write("UNMATCHED GOLD REQUIREMENTS\n")
            cf.write("-" * 100 + "\n\n")
    
            unmatched_gold = [
                (i, req) for i, req in enumerate(gold_reqs)
                if i not in matched_gold_indices
            ]
    
            if not unmatched_gold:
                cf.write("No unmatched gold requirements.\n\n")
            else:
                for gold_idx, gold_req in unmatched_gold:
                    cf.write(f"[Gold {gold_idx}]\n")
                    cf.write(f"  Type: {gold_req.get('type', '')}\n")
                    cf.write(f"  Description: {gold_req.get('description', '')}\n")
                    cf.write(f"  Source quote: {gold_req.get('source_quote', '')}\n\n")
    
            cf.write("UNMATCHED PREDICTED REQUIREMENTS\n")
            cf.write("-" * 100 + "\n\n")
    
            unmatched_pred = [
                (i, req) for i, req in enumerate(pred_reqs)
                if i not in matched_pred_indices
            ]
    
            if not unmatched_pred:
                cf.write("No unmatched predicted requirements.\n\n")
            else:
                for pred_idx, pred_req in unmatched_pred:
                    cf.write(f"[Pred {pred_idx}]\n")
                    cf.write(f"  Type: {pred_req.get('type', '')}\n")
                    cf.write(f"  Description: {pred_req.get('description', '')}\n")
                    cf.write(f"  Evidence: {pred_req.get('evidence_candidate', '')}\n")
                    cf.write(f"  Context: {pred_req.get('evidence_context', '')}\n\n")
    
            cf.write("\n\n")
    

    print(f"Saved pipeline evaluation report to: {report_path}")
    print(f"Saved per-example metrics to: {per_example_json_path}")
    print(f"Saved matched/unmatched comparison to: {comparison_path}")


if __name__ == "__main__":
    main()