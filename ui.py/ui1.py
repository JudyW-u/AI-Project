import tkinter as tk
from tkinter import messagebox
import subprocess
import os
import glob
import random
import time
import json
import sys
import threading
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
ENGINE_SOURCE = os.path.join(PROJECT_ROOT, "engine.cpp", "engine.cpp")
AUTO_ENGINE_PATH = os.path.join(
    BASE_DIR,
    "engine_autobuild.exe" if os.name == "nt" else "engine_autobuild"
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

def load_metadata():
    if not os.path.exists(METADATA_FILE):
        return {}
    try:
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def normalize_samples_input(raw_text):
    items = [x.strip() for x in raw_text.replace(" ", "").split(",") if x.strip()]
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

def save_metadata(data):
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_history_filename(filepath):
    name = os.path.basename(filepath)
    if not name.endswith(".txt"):
        return None
    parts = name[:-4].split("-")
    if len(parts) != 7:
        return None
    try:
        m_i, n_i, k_i, j_i, s_i, run_i, y_i = map(int, parts)
    except ValueError:
        return None
    return {
        "m": m_i,
        "n": n_i,
        "k": k_i,
        "j": j_i,
        "s": s_i,
        "run": run_i,
        "y": y_i,
    }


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


def build_samples(m_i, n_i):
    if mode_var.get() == "random":
        samples = sorted(random.sample(range(1, m_i + 1), n_i))
        return samples, f"Randomly selected {n_i} samples: {','.join(map(str, samples))}\n\n"

    sample_items = normalize_samples_input(entry_custom_n.get())
    if not sample_items:
        raise ValueError("Please input sample numbers (e.g., 1,5,12,34).")
    if len(sample_items) != n_i:
        raise ValueError(f"The number of inputs does not match n={n_i}.")

    samples = [int(x) for x in sample_items]
    if len(set(samples)) != len(samples):
        raise ValueError("Duplicate values detected. Please input distinct samples.")
    if any(x < 1 or x > m_i for x in samples):
        raise ValueError(f"Sample out of range. Each sample must satisfy 1 <= x <= {m_i}.")

    return samples, f"Using manual samples: {','.join(map(str, samples))}\n\n"

# ================= Core logic =================

def toggle_mode():
    if mode_var.get() == "random":
        entry_custom_n.config(state=tk.DISABLED)
    else:
        entry_custom_n.config(state=tk.NORMAL)

def load_db_files():
    listbox_db.delete(0, tk.END)
    pattern = os.path.join(BASE_DIR, "*-*-*-*-*-*-*.txt")
    files = sorted(glob.glob(pattern), key=os.path.getctime, reverse=True)
    for f in files:
        listbox_db.insert(tk.END, os.path.basename(f))

def delete_db_file():
    selection = listbox_db.curselection()
    if not selection:
        messagebox.showwarning("Warning", "Please select a file from the list first.")
        return
    filename = listbox_db.get(selection[0])
    filepath = os.path.join(BASE_DIR, filename)
    if messagebox.askyesno("Confirm Delete", f"Are you sure you want to permanently delete {filename}?"):
        os.remove(filepath)
        metadata = load_metadata()
        if filepath in metadata:
            del metadata[filepath]
        elif filename in metadata:
            del metadata[filename]
        save_metadata(metadata)
        load_db_files()
        text_results.delete(1.0, tk.END)
        text_results.insert(tk.END, f"Deleted: {filename}\n")

def read_db_file():
    selection = listbox_db.curselection()
    if not selection:
        messagebox.showwarning("Warning", "Please select a file from the list first.")
        return
    filename = listbox_db.get(selection[0])
    filepath = os.path.join(BASE_DIR, filename)
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    metadata = load_metadata()
    run_info = metadata.get(filepath) or metadata.get(filename)
    parsed = parse_history_filename(filename)
    text_results.delete(1.0, tk.END)
    text_results.insert(tk.END, f"=== Loaded from history: {filename} ===\n\n")
    if run_info:
        text_results.insert(tk.END, f"Elapsed (history): {run_info.get('elapsed_seconds', 0):.4f} s\n")
    else:
        text_results.insert(tk.END, "Elapsed (history): N/A\n")

    # Show optimal group count (y) if available.
    y_from_meta = None if not isinstance(run_info, dict) else run_info.get("result_count")
    y = y_from_meta if y_from_meta is not None else (parsed["y"] if parsed else None)
    if y is not None:
        text_results.insert(tk.END, f"Optimal group count (y): {y}\n\n")
    else:
        text_results.insert(tk.END, "Optimal group count (y): N/A\n\n")
    text_results.insert(tk.END, content)

def clear_screen():
    text_results.delete(1.0, tk.END)


def append_status_message(m_i, n_i, k_i, j_i, s_i):
    scale_score = n_i * k_i * j_i + s_i
    if scale_score > 180000 or n_i > 20 or k_i > 6:
        text_results.insert(tk.END, "High-load approximate mode: prioritizing speed.\n")
    elif scale_score > 50000:
        text_results.insert(tk.END, "Fast mode: reducing some low-value computations.\n")
    else:
        text_results.insert(tk.END, "Standard mode.\n")
    text_results.insert(tk.END, "\n")


def set_ui_running(running):
    state = tk.DISABLED if running else tk.NORMAL
    for widget in (
        btn_execute,
        btn_read,
        btn_delete,
        btn_open,
        btn_clear,
        entry_m,
        entry_n,
        entry_k,
        entry_j,
        entry_s,
    ):
        widget.config(state=state)
    if mode_var.get() == "input":
        entry_custom_n.config(state=state)
    if running:
        window.config(cursor="watch")
    else:
        window.config(cursor="")


def run_engine_background(m_i, n_i, k_i, j_i, s_i, samples_str, samples):
    try:
        engine_path = resolve_engine_path()
        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"Engine binary not found: {engine_path}")

        start_time = time.time()
        subprocess.run(
            [engine_path, str(m_i), str(n_i), str(k_i), str(j_i), str(s_i), samples_str],
            cwd=BASE_DIR,
            check=True,
        )
        elapsed_time = time.time() - start_time

        search_pattern = os.path.join(BASE_DIR, f"{m_i}-{n_i}-{k_i}-{j_i}-{s_i}-*-*.txt")
        files = glob.glob(search_pattern)
        if not files:
            window.after(0, lambda: messagebox.showwarning("Notice", "No result file found."))
            return

        latest_file = max(files, key=os.path.getctime)
        latest_name = os.path.basename(latest_file)

        with open(latest_file, 'r', encoding='utf-8') as f:
            result_content = f.read()
        parsed_latest = parse_history_filename(latest_name)
        result_count = parsed_latest["y"] if parsed_latest else None

        def update_ui():
            text_results.insert(tk.END, f"Engine: {os.path.basename(engine_path)}\n")
            text_results.insert(tk.END, f"Completed. Result saved to: {latest_name}\n")
            text_results.insert(tk.END, "-"*50 + "\n")
            text_results.insert(tk.END, f"Elapsed: {elapsed_time:.4f} s\n")
            if result_count is not None:
                text_results.insert(tk.END, f"Optimal group count (y): {result_count}\n")
            text_results.insert(tk.END, "-"*50 + "\n")
            text_results.insert(tk.END, result_content)

            metadata = load_metadata()
            metadata[latest_file] = {
                "elapsed_seconds": elapsed_time,
                "result_count": result_count,
                "samples": list(samples),
            }
            save_metadata(metadata)
            load_db_files()
            set_ui_running(False)

        window.after(0, update_ui)
    except Exception as e:
        def show_error():
            set_ui_running(False)
            messagebox.showerror("System Error", f"Failed to run C++ engine: {e}")
        window.after(0, show_error)

def execute_engine():
    raw_values = {
        "m": entry_m.get(),
        "n": entry_n.get(),
        "k": entry_k.get(),
        "j": entry_j.get(),
        "s": entry_s.get(),
    }

    if not all(raw_values.values()):
        messagebox.showwarning("Warning", "Please fill in all parameters.")
        return

    try:
        m_i, n_i, k_i, j_i, s_i = (int(raw_values[key]) for key in ("m", "n", "k", "j", "s"))
    except ValueError:
        messagebox.showerror("Error", "Invalid input: please enter integers only.")
        return

    error_message = validate_parameters(m_i, n_i, k_i, j_i, s_i)
    if error_message:
        messagebox.showerror("Error", error_message)
        return

    try:
        samples, intro_message = build_samples(m_i, n_i)
        samples_str = ",".join(map(str, samples))
        text_results.delete(1.0, tk.END)
        text_results.insert(tk.END, intro_message)
    except ValueError as e:
        message = str(e)
        if "invalid literal" in message:
            message = "Invalid input: please enter numbers only."
        messagebox.showerror("Error", message)
        return
    except Exception as e:
        messagebox.showerror("Error", str(e))
        return

    text_results.insert(
        tk.END,
        f"Running C++ engine...\nParameters: m={m_i}, n={n_i}, k={k_i}, j={j_i}, s={s_i}\n"
    )
    append_status_message(m_i, n_i, k_i, j_i, s_i)
    text_results.insert(tk.END, "Running in background, please wait...\n\n")
    set_ui_running(True)
    window.update()

    worker = threading.Thread(
        target=run_engine_background,
        args=(m_i, n_i, k_i, j_i, s_i, samples_str, samples),
        daemon=True
    )
    worker.start()


def open_result_folder():
    try:
        if os.name == "nt":
            os.startfile(BASE_DIR)
        elif sys.platform == "darwin":
            subprocess.run(["open", BASE_DIR], check=False)
        else:
            subprocess.run(["xdg-open", BASE_DIR], check=False)
    except Exception as e:
        messagebox.showerror("System Error", f"Failed to open folder: {e}")


# ================= UI layout =================
window = tk.Tk()
window.title("An Optimal Samples Selection System")
window.geometry("900x650")

tk.Label(window, text="An Optimal Samples Selection System", font=("Arial", 18, "bold"), fg="darkblue").pack(pady=10)

frame_main = tk.Frame(window)
frame_main.pack(fill="both", expand=True, padx=10, pady=5)

frame_left = tk.Frame(frame_main)
frame_left.pack(side="left", fill="y", padx=10)

frame_right = tk.Frame(frame_main)
frame_right.pack(side="right", fill="both", expand=True, padx=10)

frame_inputs = tk.LabelFrame(frame_left, text="Parameters")
frame_inputs.pack(fill="x", pady=5)

tk.Label(frame_inputs, text="m (total):").grid(row=0, column=0, padx=5, pady=2, sticky="w")
entry_m = tk.Entry(frame_inputs, width=10)
entry_m.grid(row=0, column=1, padx=5, pady=2)
tk.Label(frame_inputs, text="Range: 45 <= m <= 54", fg="gray").grid(row=0, column=2, padx=5, pady=2, sticky="w")

tk.Label(frame_inputs, text="n (samples):").grid(row=1, column=0, padx=5, pady=2, sticky="w")
entry_n = tk.Entry(frame_inputs, width=10)
entry_n.grid(row=1, column=1, padx=5, pady=2)
tk.Label(frame_inputs, text="Range: 7 <= n <= 25 and n <= m", fg="gray").grid(row=1, column=2, padx=5, pady=2, sticky="w")

tk.Label(frame_inputs, text="k (block size):").grid(row=2, column=0, padx=5, pady=2, sticky="w")
entry_k = tk.Entry(frame_inputs, width=10)
entry_k.grid(row=2, column=1, padx=5, pady=2)
tk.Label(frame_inputs, text="Range: 4 <= k <= 7 and k <= n", fg="gray").grid(row=2, column=2, padx=5, pady=2, sticky="w")

tk.Label(frame_inputs, text="j:").grid(row=3, column=0, padx=5, pady=2, sticky="w")
entry_j = tk.Entry(frame_inputs, width=10)
entry_j.grid(row=3, column=1, padx=5, pady=2)
tk.Label(frame_inputs, text="Range: s <= j <= k", fg="gray").grid(row=3, column=2, padx=5, pady=2, sticky="w")

tk.Label(frame_inputs, text="s:").grid(row=4, column=0, padx=5, pady=2, sticky="w")
entry_s = tk.Entry(frame_inputs, width=10)
entry_s.grid(row=4, column=1, padx=5, pady=2)
tk.Label(frame_inputs, text="Range: 3 <= s <= 7 and s <= j", fg="gray").grid(row=4, column=2, padx=5, pady=2, sticky="w")

frame_mode = tk.LabelFrame(frame_left, text="Sample source")
frame_mode.pack(fill="x", pady=5)

mode_var = tk.StringVar(value="random")
tk.Radiobutton(frame_mode, text="Random", variable=mode_var, value="random", command=toggle_mode).pack(anchor="w")
tk.Radiobutton(frame_mode, text="Manual input", variable=mode_var, value="input", command=toggle_mode).pack(anchor="w")
entry_custom_n = tk.Entry(frame_mode, width=25, state=tk.DISABLED)
entry_custom_n.pack(pady=5, padx=5)
tk.Label(frame_mode, text="Manual input: n distinct integers, each in [1, m].", fg="gray").pack(anchor="w", padx=5)

btn_execute = tk.Button(frame_left, text="★ Execute", command=execute_engine, bg="lightgreen", font=("Arial", 10, "bold"))
btn_execute.pack(fill="x", pady=10)

btn_clear = tk.Button(frame_left, text="Clear", command=clear_screen)
btn_clear.pack(fill="x", pady=2)

frame_db = tk.LabelFrame(frame_right, text="History files")
frame_db.pack(fill="x", pady=5)

listbox_db = tk.Listbox(frame_db, height=6)
listbox_db.pack(side="left", fill="x", expand=True, padx=5, pady=5)

scrollbar = tk.Scrollbar(frame_db)
scrollbar.pack(side="right", fill="y")
listbox_db.config(yscrollcommand=scrollbar.set)
scrollbar.config(command=listbox_db.yview)

frame_db_btns = tk.Frame(frame_right)
frame_db_btns.pack(fill="x", pady=2)
btn_read = tk.Button(frame_db_btns, text="Read", command=read_db_file, bg="lightblue")
btn_read.pack(side="left", expand=True, fill="x", padx=2)
btn_delete = tk.Button(frame_db_btns, text="Delete", command=delete_db_file, bg="lightcoral")
btn_delete.pack(side="left", expand=True, fill="x", padx=2)
btn_open = tk.Button(frame_db_btns, text="Open Folder", command=open_result_folder, bg="khaki")
btn_open.pack(side="left", expand=True, fill="x", padx=2)

tk.Label(frame_right, text="Output:").pack(anchor="w")
text_results = tk.Text(frame_right, height=20)
text_results.pack(fill="both", expand=True, pady=5)

load_db_files()
window.mainloop()
