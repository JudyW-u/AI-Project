import argparse
import glob
import json
import os
import random
import re
import subprocess
import time
import uuid
from pathlib import Path

import gradio as gr


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
ENGINE_SOURCE = os.path.join(PROJECT_ROOT, "engine.cpp", "engine.cpp")
AUTO_ENGINE_PATH = os.path.join(
    BASE_DIR,
    "engine_autobuild.exe" if os.name == "nt" else "engine_autobuild",
)
LEGACY_ENGINE_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "engine.cpp", "engine"),
    os.path.join(PROJECT_ROOT, "engine.cpp", "engine_opt_v2"),
    os.path.join(PROJECT_ROOT, "engine.cpp", "engine_test"),
    os.path.join(BASE_DIR, "engine_opt_v2"),
]

METADATA_FILE = os.path.join(BASE_DIR, "run_history.json")

M_MIN, M_MAX = 45, 54
N_MIN, N_MAX = 7, 25
K_MIN, K_MAX = 4, 7
S_MIN, S_MAX = 3, 7

_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


def _title_from_key(key: str) -> str:
    return key.replace("_", " ").strip().title()


def _unescape_js_string(value: str) -> str:
    if "\\" not in value:
        return value
    return (
        value.replace("\\\\", "\\")
        .replace('\\"', '"')
        .replace("\\n", "\n")
        .replace("\\r", "\r")
        .replace("\\t", "\t")
    )


def _extract_kv_strings_from_js(js_text: str) -> dict[str, str]:
    """
    Best-effort extraction of `key: "value"` string pairs from Gradio's bundled locale JS.
    This is used to override locale strings to ASCII-only English for classrooms where browsers
    may prefer Chinese UI languages.
    """
    pairs: dict[str, str] = {}
    pattern = re.compile(r'([A-Za-z][A-Za-z0-9_]*)\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"')
    for match in pattern.finditer(js_text):
        k, v = match.group(1), match.group(2)
        v = _unescape_js_string(v)
        pairs[k] = v
    return pairs


def build_force_english_i18n() -> gr.I18n | None:
    gradio_root = Path(gr.__file__).resolve().parent
    candidates = sorted(gradio_root.glob("templates/frontend/assets/zh-CN-*.js"))
    if not candidates:
        return None

    try:
        zh_js = candidates[0].read_text(encoding="utf-8")
    except Exception:
        return None

    raw_pairs = _extract_kv_strings_from_js(zh_js)
    if not raw_pairs:
        return None

    english_flat: dict[str, str] = {}
    for key, value in raw_pairs.items():
        if not key.replace("_", "").isalnum():
            continue
        if _CHINESE_RE.search(value):
            english_flat[key] = _title_from_key(key)
        else:
            # Keep already-ASCII strings (often proper nouns / symbols)
            english_flat[key] = value

    if not english_flat:
        return None

    # Provide the same flat English map for common browser locale tags.
    return gr.I18n(
        en=english_flat,
        zh=english_flat,
        **{"zh-CN": english_flat, "zh-TW": english_flat},
    )


def load_metadata():
    if not os.path.exists(METADATA_FILE):
        return {}
    try:
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_metadata(data):
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def normalize_samples_input(raw_text: str):
    items = [x.strip() for x in (raw_text or "").replace(" ", "").split(",") if x.strip()]
    return items


def ensure_built_engine():
    if not os.path.exists(ENGINE_SOURCE):
        return None, f"Engine source not found: {ENGINE_SOURCE}"

    needs_build = (
        not os.path.exists(AUTO_ENGINE_PATH)
        or os.path.getmtime(AUTO_ENGINE_PATH) < os.path.getmtime(ENGINE_SOURCE)
    )
    if not needs_build and os.access(AUTO_ENGINE_PATH, os.X_OK):
        return AUTO_ENGINE_PATH, None

    compile_errors = []
    compiler_candidates = ["c++", "g++", "clang++"]
    compile_flags = ["-std=c++17", "-O2"]
    if os.name != "nt":
        compile_flags.append("-pthread")

    for compiler in compiler_candidates:
        try:
            subprocess.run(
                [compiler, *compile_flags, ENGINE_SOURCE, "-o", AUTO_ENGINE_PATH],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            if os.path.exists(AUTO_ENGINE_PATH):
                if os.name != "nt":
                    os.chmod(AUTO_ENGINE_PATH, 0o755)
                return AUTO_ENGINE_PATH, None
            compile_errors.append(f"{compiler}: Compile succeeded but output binary was not created.")
        except FileNotFoundError:
            compile_errors.append(f"{compiler}: Not installed or not in PATH.")
        except subprocess.CalledProcessError as exc:
            details = (exc.stderr or exc.stdout or "").strip()
            compile_errors.append(f"{compiler}: {details or 'Compilation failed.'}")

    return None, "\n".join(compile_errors)


def resolve_engine_path():
    built_engine, build_error = ensure_built_engine()
    if built_engine:
        return built_engine

    for path in LEGACY_ENGINE_CANDIDATES:
        if os.path.exists(path) and os.access(path, os.X_OK):
            return path

    raise FileNotFoundError(
        "Unable to obtain a runnable engine.\n"
        f"Auto-build errors:\n{build_error or 'None'}"
    )


def parse_history_filename(filename: str):
    name = os.path.basename(filename)
    if not name.endswith(".txt"):
        return None
    parts = name[:-4].split("-")
    if len(parts) != 7:
        return None
    try:
        m_i, n_i, k_i, j_i, s_i, run_i, y_i = map(int, parts)
    except ValueError:
        return None
    return {"m": m_i, "n": n_i, "k": k_i, "j": j_i, "s": s_i, "run": run_i, "y": y_i}


def validate_parameters(m_i, n_i, k_i, j_i, s_i):
    if m_i < M_MIN or m_i > M_MAX:
        return f"Invalid range for m: {M_MIN} <= m <= {M_MAX}."
    if n_i < N_MIN or n_i > N_MAX:
        return f"Invalid range for n: {N_MIN} <= n <= {N_MAX}."
    if k_i < K_MIN or k_i > K_MAX:
        return f"Invalid range for k: {K_MIN} <= k <= {K_MAX}."
    if s_i < S_MIN or s_i > S_MAX:
        return f"Invalid range for s: {S_MIN} <= s <= {S_MAX}."
    if n_i > min(m_i, 63):
        return f"Invalid relation: must satisfy n <= min(m, 63). Current max is {min(m_i, 63)}."
    if k_i > n_i:
        return "Invalid relation: must satisfy k <= n."
    if j_i < s_i or j_i > k_i:
        return "Invalid relation: must satisfy s <= j <= k."
    return None


def build_samples(mode: str, m_i: int, n_i: int, manual_samples_text: str):
    if mode == "Random":
        samples = sorted(random.sample(range(1, m_i + 1), n_i))
        return samples, f"Randomly selected {n_i} samples: {','.join(map(str, samples))}\n"

    sample_items = normalize_samples_input(manual_samples_text)
    if not sample_items:
        raise ValueError("Please input sample numbers (e.g., 1,5,12,34).")
    if len(sample_items) != n_i:
        raise ValueError(f"The number of inputs does not match n={n_i}.")

    samples = [int(x) for x in sample_items]
    if len(set(samples)) != len(samples):
        raise ValueError("Duplicate values detected. Please input distinct samples.")
    if any(x < 1 or x > m_i for x in samples):
        raise ValueError(f"Sample out of range. Each sample must satisfy 1 <= x <= {m_i}.")

    return samples, f"Using manual samples: {','.join(map(str, samples))}\n"


def run_engine(m_i, n_i, k_i, j_i, s_i, sample_mode, manual_samples):
    try:
        m_i, n_i, k_i, j_i, s_i = int(m_i), int(n_i), int(k_i), int(j_i), int(s_i)
    except Exception:
        return "Error: Invalid input types. Please enter integers for m/n/k/j/s.", "", ""

    error = validate_parameters(m_i, n_i, k_i, j_i, s_i)
    if error:
        return f"Error: {error}", "", ""

    try:
        samples, intro = build_samples(sample_mode, m_i, n_i, manual_samples)
    except Exception as exc:
        return f"Error: {exc}", "", ""

    engine_path = resolve_engine_path()
    samples_str = ",".join(map(str, samples))

    run_id = uuid.uuid4().hex[:10]
    run_dir = os.path.join(BASE_DIR, "web_runs", f"{int(time.time())}_{run_id}")
    os.makedirs(run_dir, exist_ok=True)

    start_time = time.time()
    proc = subprocess.run(
        [engine_path, str(m_i), str(n_i), str(k_i), str(j_i), str(s_i), samples_str],
        cwd=run_dir,
        capture_output=True,
        text=True,
    )
    elapsed = time.time() - start_time

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()

    pattern = os.path.join(run_dir, f"{m_i}-{n_i}-{k_i}-{j_i}-{s_i}-*-*.txt")
    files = glob.glob(pattern)
    latest_file = max(files, key=os.path.getctime) if files else None

    result_text = []
    result_text.append(intro.rstrip())
    result_text.append(f"Engine: {os.path.basename(engine_path)}")
    result_text.append(f"Parameters: m={m_i}, n={n_i}, k={k_i}, j={j_i}, s={s_i}")
    result_text.append(f"Elapsed: {elapsed:.4f} s")
    if proc.returncode != 0:
        result_text.append(f"Exit code: {proc.returncode}")
        if stderr:
            result_text.append("\n--- stderr ---\n" + stderr)
        if stdout:
            result_text.append("\n--- stdout ---\n" + stdout)
        return "\n".join(result_text), "", ""

    y = None
    filename = ""
    content = ""
    if latest_file:
        filename = os.path.basename(latest_file)
        parsed = parse_history_filename(filename)
        if parsed:
            y = parsed.get("y")
        with open(latest_file, "r", encoding="utf-8") as f:
            content = f.read()

        result_text.append(f"Result file: {filename}")
        result_text.append(f"Optimal group count (y): {y if y is not None else 'N/A'}")
        if stdout:
            result_text.append("\n--- engine stdout ---\n" + stdout)
        if stderr:
            result_text.append("\n--- engine stderr ---\n" + stderr)

        metadata = load_metadata()
        metadata[latest_file] = {
            "elapsed_seconds": elapsed,
            "result_count": y,
            "samples": list(samples),
            "web_run_dir": run_dir,
        }
        save_metadata(metadata)
    else:
        result_text.append("Result file: N/A (no output file found)")
        if stdout:
            result_text.append("\n--- engine stdout ---\n" + stdout)
        if stderr:
            result_text.append("\n--- engine stderr ---\n" + stderr)

    return "\n".join(result_text), filename, content


def build_app():
    with gr.Blocks(title="Optimal Samples Selection") as demo:
        gr.Markdown("## Optimal Samples Selection (Web)")
        with gr.Row():
            with gr.Column(scale=1):
                m = gr.Number(label="m (total)", value=45, precision=0)
                n = gr.Number(label="n (samples)", value=7, precision=0)
                k = gr.Number(label="k (block size)", value=6, precision=0)
                j = gr.Number(label="j", value=5, precision=0)
                s = gr.Number(label="s", value=5, precision=0)

                sample_mode = gr.Radio(
                    choices=["Random", "Manual"],
                    value="Random",
                    label="Sample source",
                )
                manual_samples = gr.Textbox(
                    label="Manual samples (comma-separated)",
                    placeholder="e.g. 1,5,12,34, ...",
                    lines=2,
                )
                run_btn = gr.Button("Run", variant="primary")

            with gr.Column(scale=2):
                status = gr.Textbox(label="Run log", lines=14)
                result_filename = gr.Textbox(label="Result filename")
                result_content = gr.Textbox(label="Result content", lines=18)

        sample_mode.change(
            fn=lambda mode: gr.update(visible=(mode == "Manual")),
            inputs=[sample_mode],
            outputs=[manual_samples],
        )

        run_btn.click(
            fn=run_engine,
            inputs=[m, n, k, j, s, sample_mode, manual_samples],
            outputs=[status, result_filename, result_content],
        )

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    app = build_app()
    i18n = build_force_english_i18n()
    app.queue(default_concurrency_limit=2).launch(
        server_name=args.host,
        server_port=args.port,
        share=False,
        i18n=i18n,
        footer_links=["api"],
    )


if __name__ == "__main__":
    main()

