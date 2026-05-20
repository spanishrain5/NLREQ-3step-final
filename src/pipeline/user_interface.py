from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DEFAULT_REPORTS_DIR = APP_DIR.parent.parent / "reports" / "pipeline"
EXAMPLE_TRANSCRIPT_PATH = APP_DIR.parent.parent / "data" / "raw" / "example_transcript.txt"


def load_module_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def latest_run_dir(reports_dir: Path) -> Optional[Path]:
    if not reports_dir.exists():
        return None
    subdirs = [p for p in reports_dir.iterdir() if p.is_dir()]
    if not subdirs:
        return None
    return max(subdirs, key=lambda p: p.stat().st_mtime)


def read_json_if_exists(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_text_if_exists(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def find_file(run_dir: Optional[Path], filename: str) -> Optional[Path]:
    if run_dir is None:
        return None
    path = run_dir / filename
    return path if path.exists() else None


def safe_chdir_project_root() -> None:
    os.chdir(APP_DIR)
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))


def normalize(text: str) -> str:
    if not text:
        return ""
    text = text.strip()
    text = re.sub(r"[.!?]+$", "", text)
    return text.lower()

def display_requirements(result: Dict[str, Any]) -> None:
    requirements = result.get("requirements", [])
    candidates = result.get("candidates", [])

    if requirements:
        st.subheader("Reikalavimai")

        for idx, req in enumerate(requirements, start=1):
            with st.container(border=True):
                st.markdown(f"**[{idx}]**")
                st.write("**Tipas:**", req.get('type', 'unknown'))
                st.write("**Aprašymas:**", req.get("description", ""))

                candidate = (req.get("evidence_candidate", "") or "").strip()
                context = (req.get("evidence_context", "") or "").strip()

                st.write("**Reikalavimą išreiškianti teksto dalis:**", candidate)

                if normalize(context) != normalize(candidate):
                    st.write("**Kontekstas:**", context)


def display_run_files(run_dir: Optional[Path], file_names: list[str]) -> None:
    if run_dir is None:
        st.info("No report folder was found yet.")
        return

    st.write(f"**Report folder:** `{run_dir}`")
    for name in file_names:
        path = run_dir / name
        if path.exists():
            mime = "application/json" if path.suffix == ".json" else "text/plain"
            st.download_button(
                label=f"Download {name}",
                data=path.read_bytes(),
                file_name=name,
                mime=mime,
                key=f"download-{run_dir.name}-{name}",
            )


def run_single_transcript(transcript_text: str) -> Tuple[Dict[str, Any], Optional[Path]]:
    safe_chdir_project_root()
    run_pipeline_module = load_module_from_file("run_pipeline_ui", APP_DIR / "run_pipeline.py")
    result = run_pipeline_module.run_pipeline(
        transcript=transcript_text,
        step1_threshold=run_pipeline_module.STEP1_THRESHOLD,
        step1_top_k=run_pipeline_module.STEP1_TOP_K,
        step2_include_source_quote=True,
        step2_include_context=False,
        step2_include_full_transcript=True,
        step3_include_description=True,
        step3_include_source_quote=False,
        write_reports=True,
    )
    run_dir = getattr(run_pipeline_module, "REPORTS_DIR", None)
    return result, Path(run_dir) if run_dir else latest_run_dir(DEFAULT_REPORTS_DIR)


def run_full_evaluation() -> Tuple[Optional[Path], Optional[str], Optional[Any]]:
    safe_chdir_project_root()
    eval_module = load_module_from_file("evaluate_pipeline_ui", APP_DIR / "evaluate_pipeline.py")
    before = latest_run_dir(DEFAULT_REPORTS_DIR)
    eval_module.main()
    after = latest_run_dir(DEFAULT_REPORTS_DIR)
    run_dir = after or before

    report_text = read_text_if_exists(run_dir / "pipeline_eval_report.txt") if run_dir else None
    per_example = read_json_if_exists(run_dir / "per_example_metrics.json") if run_dir else None
    return run_dir, report_text, per_example

def get_dummy_result() -> Dict[str, Any]:
    return {
        "requirements": [
            {
                "type": "functional",
                "description": "The system shall allow users to upload documents.",
                "evidence_candidate": "We need users to upload files easily.",
                "evidence_context": "We need users to upload files easily."
            },
            {
                "type": "non-functional",
                "description": "Response time shall not exceed 2 seconds.",
                "evidence_candidate": "It should be fast, no waiting.",
                "evidence_context": "It should be fast, no waiting. Loading anything shouldn't take more than 2 seconds."
            },
            {
                "type": "functional",
                "description": "The system shall generate audit logs.",
                "evidence_candidate": "We need to track all actions.",
                "evidence_context": "We need to track all actions."
            }
        ],
        "candidates": []
    }


st.set_page_config(page_title="Vartotojo reikalavimų gavimo sistema", layout="wide")
st.title("Vartotojo reikalavimų gavimo sistema")

# with st.sidebar:
#     st.header("Files")
#     st.write(f"App folder: `{APP_DIR}`")
#     debug_mode = st.checkbox("Debug mode (dummy data)")

st.write("Šios sistemos paskirtis yra automatiškai gauti vartotojo reikalavimus iš reikalavimų rinkimo interviu transkriptų. Išvestis kiekvienam reikalavimui - aprašymas, tipas (funkcinis/nefunkcinis) ir reikalavimą išreiškianti teksto dalis bei naudotas kontekstas.")

st.subheader("Naudojimo instrukcija:")
st.markdown("""
1. Paruoškite transkriptą įvesčiai: transkriptas turi būti .txt faile, parašytas paprastu tekstu anglų kalba ir suskirstytas į pašnekovų pasisakymus, atskirtus tuščiomis eilutėmis.
2. Įkelkite transkripto .txt failą arba įkopijuokite transkripto tekstą ir paspauskite "Pradėti".
            """)

st.markdown("<br><br>", unsafe_allow_html=True)


uploaded = st.file_uploader("Transkripto .txt failas", type=["txt"])
default_text = """FORMATO PAVYZDYS:

Analyst: Thanks for making time. Uh—how’s your week going? I’m guessing… audits?

Stakeholder (Compliance Officer): laughs Always audits. And a policy refresh. And a “quick” data retention question that turned into a two-hour meeting. So yeah—busy, but let’s do this.

Analyst: Right, I see. Big picture: what do you need from a document approval workflow app, from a compliance point of view?

Stakeholder: Okay, so… compliance is basically making sure the agency can prove what it did, when, and why. I need the app to enforce controls—classification, approvals, segregation of duties—and also make evidence easy to produce. That means immutable audit logs, version history, and the ability to demonstrate that the correct people reviewed the correct version. We also have retention schedules, legal holds, and data residency rules that aren’t optional. Imagine a bank vault ledger: if the vault is secure but the ledger is messy, you still can’t prove anything. The app needs both: secure storage and clean, verifiable records.
"""
# if EXAMPLE_TRANSCRIPT_PATH.exists():
#     default_text = EXAMPLE_TRANSCRIPT_PATH.read_text(encoding="utf-8")

pasted_text = st.text_area("Transkripto tekstas", placeholder=default_text, height=320)

transcript_text = None
if uploaded is not None:
    transcript_text = uploaded.read().decode("utf-8", errors="replace")
    st.info("Transkripto failas įkeltas.")
elif pasted_text.strip():
    transcript_text = pasted_text.strip()

if st.button("Pradėti"):
    try:
        # if debug_mode:
        #     st.info("Running in DEBUG mode (dummy data).")
        #     result = get_dummy_result()
        #     run_dir = None
        # else:
        if not transcript_text or not transcript_text.strip():
            st.warning("Įkelkite transkripto failą ar įkopijuokite tekstą.")
            st.stop()

        with st.spinner("Vykdomas reikalavimų gavimas..."):
            result, run_dir = run_single_transcript(transcript_text)

        st.success("Reikalavimų gavimas baigtas.")

        st.markdown("<br><br>", unsafe_allow_html=True)

        display_requirements(result)

        requirements = result.get("requirements", [])
        if requirements:
            json_data = json.dumps(requirements, indent=2, ensure_ascii=False)

            st.download_button(
                label="Atsisiųsti reikalavimus (JSON)",
                data=json_data,
                file_name="requirements.json",
                mime="application/json"
            )

    except Exception:
        st.error("Reikalavimų gavimas nepavyko.")
        st.code(traceback.format_exc())
