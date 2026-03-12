"""
Interactive configuration wizard for the RAG agent.

Run this script to visually browse and set:
  - project_dirs  (folders containing your source code)
  - dsa_dirs      (folders containing DSA problem files / .json DSA files)

Changes are saved back to config.local.json (or any config file you specify).

Usage:
    python scripts/configure.py
    python scripts/configure.py --config path/to/config.local.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

# ── make sure the project root is importable ──────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

_DEFAULT_CONFIG = _ROOT / "config.local.json"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load(config_path: Path) -> dict:
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save(config_path: Path, cfg: dict) -> None:
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4)


def _rel(path_str: str) -> str:
    """Return a path relative to CWD when possible, otherwise absolute."""
    try:
        return str(Path(path_str).relative_to(Path.cwd()))
    except ValueError:
        return path_str


# ─────────────────────────────────────────────────────────────────────────────
# PathListFrame — reusable widget: a labelled list of paths + Add/Remove btns
# ─────────────────────────────────────────────────────────────────────────────

class PathListFrame(ttk.LabelFrame):
    """A LabelFrame that holds a scrollable list of paths with Add/Remove controls."""

    def __init__(
        self,
        parent,
        label: str,
        allow_files: bool = False,
        file_types: list[tuple[str, str]] | None = None,
        **kwargs,
    ):
        super().__init__(parent, text=label, padding=8, **kwargs)
        self._allow_files = allow_files
        self._file_types = file_types or [("All files", "*.*")]

        # ── listbox + scrollbar ──
        frame = ttk.Frame(self)
        frame.pack(fill=tk.BOTH, expand=True)

        self._listbox = tk.Listbox(
            frame,
            selectmode=tk.EXTENDED,
            height=6,
            font=("Consolas", 10),
            bg="#1e1e2e",
            fg="#cdd6f4",
            selectbackground="#89b4fa",
            selectforeground="#1e1e2e",
            bd=0,
            highlightthickness=1,
            highlightcolor="#45475a",
            activestyle="none",
        )
        sb = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self._listbox.yview)
        self._listbox.configure(yscrollcommand=sb.set)
        self._listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        # ── button row ──
        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill=tk.X, pady=(6, 0))

        ttk.Button(
            btn_frame, text="＋ Add Folder", command=self._add_folder, width=14
        ).pack(side=tk.LEFT, padx=(0, 4))

        if allow_files:
            ttk.Button(
                btn_frame, text="＋ Add File", command=self._add_file, width=12
            ).pack(side=tk.LEFT, padx=(0, 4))

        ttk.Button(
            btn_frame, text="✕ Remove", command=self._remove_selected, width=10
        ).pack(side=tk.LEFT)

    # ── public API ────────────────────────────────────────────────────────────

    def set_paths(self, paths: list[str]) -> None:
        self._listbox.delete(0, tk.END)
        for p in paths:
            self._listbox.insert(tk.END, p)

    def get_paths(self) -> list[str]:
        return list(self._listbox.get(0, tk.END))

    # ── private ───────────────────────────────────────────────────────────────

    def _add_folder(self) -> None:
        initial = self._guess_initial_dir()
        folder = filedialog.askdirectory(
            title="Select folder",
            initialdir=initial,
            mustexist=True,
        )
        if folder:
            rel = _rel(folder)
            if rel not in self.get_paths():
                self._listbox.insert(tk.END, rel)

    def _add_file(self) -> None:
        initial = self._guess_initial_dir()
        files = filedialog.askopenfilenames(
            title="Select file(s)",
            initialdir=initial,
            filetypes=self._file_types,
        )
        for f in files:
            rel = _rel(f)
            if rel not in self.get_paths():
                self._listbox.insert(tk.END, rel)

    def _remove_selected(self) -> None:
        # Delete in reverse so indices stay valid
        for idx in reversed(self._listbox.curselection()):
            self._listbox.delete(idx)

    def _guess_initial_dir(self) -> str:
        existing = self.get_paths()
        if existing:
            p = Path(existing[-1])
            if p.is_dir():
                return str(p)
            if p.parent.is_dir():
                return str(p.parent)
        return str(_ROOT)


# ─────────────────────────────────────────────────────────────────────────────
# Main wizard window
# ─────────────────────────────────────────────────────────────────────────────

class ConfigWizard(tk.Tk):
    def __init__(self, config_path: Path):
        super().__init__()
        self._config_path = config_path
        self._cfg = _load(config_path)

        self.title("RAG Agent — Path Configuration")
        self.resizable(True, True)
        self.minsize(620, 500)
        self._apply_theme()
        self._build_ui()
        self._populate()
        self._center()

    # ── theme ─────────────────────────────────────────────────────────────────

    def _apply_theme(self) -> None:
        self.configure(bg="#1e1e2e")
        style = ttk.Style(self)
        style.theme_use("clam")

        bg        = "#1e1e2e"
        surface   = "#313244"
        accent    = "#89b4fa"
        fg        = "#cdd6f4"
        fg_dim    = "#a6adc8"
        btn_bg    = "#45475a"
        btn_active= "#585b70"

        style.configure(".", background=bg, foreground=fg, font=("Segoe UI", 10))
        style.configure("TFrame", background=bg)
        style.configure(
            "TLabelframe",
            background=bg,
            bordercolor=surface,
            relief="solid",
            borderwidth=1,
        )
        style.configure("TLabelframe.Label", background=bg, foreground=accent, font=("Segoe UI", 10, "bold"))
        style.configure(
            "TButton",
            background=btn_bg,
            foreground=fg,
            borderwidth=0,
            focusthickness=0,
            padding=(8, 4),
        )
        style.map("TButton", background=[("active", btn_active)])
        style.configure(
            "Save.TButton",
            background=accent,
            foreground=bg,
            font=("Segoe UI", 10, "bold"),
        )
        style.map("Save.TButton", background=[("active", "#74c7ec")])
        style.configure("TScrollbar", background=surface, troughcolor=bg, borderwidth=0)
        style.configure("TLabel", background=bg, foreground=fg_dim)
        style.configure("Info.TLabel", background=bg, foreground=fg_dim, font=("Segoe UI", 9))

    # ── UI ───────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root_pad = ttk.Frame(self, padding=16)
        root_pad.pack(fill=tk.BOTH, expand=True)

        # ─ header ─
        header = ttk.Frame(root_pad)
        header.pack(fill=tk.X, pady=(0, 14))
        ttk.Label(
            header,
            text="📂  RAG Path Configuration",
            font=("Segoe UI", 14, "bold"),
            foreground="#cba6f7",
        ).pack(side=tk.LEFT)
        ttk.Label(
            header,
            text=f"  ·  {self._config_path.name}",
            style="Info.TLabel",
        ).pack(side=tk.LEFT, pady=(4, 0))

        # ─ config file row ─
        cfg_frame = ttk.Frame(root_pad)
        cfg_frame.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(cfg_frame, text="Config file:", style="Info.TLabel").pack(side=tk.LEFT)
        self._cfg_var = tk.StringVar(value=str(self._config_path))
        ttk.Entry(cfg_frame, textvariable=self._cfg_var, state="readonly", width=55).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Button(cfg_frame, text="Browse…", command=self._browse_config).pack(side=tk.LEFT)

        # ─ project dirs ─
        self._proj_frame = PathListFrame(
            root_pad,
            label="Project Directories  (source code folders to index)",
            allow_files=False,
        )
        self._proj_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        # ─ dsa dirs / files ─
        self._dsa_frame = PathListFrame(
            root_pad,
            label="DSA Directories / Files  (DSA problem folders or JSON files)",
            allow_files=True,
            file_types=[
                ("JSON files", "*.json"),
                ("Markdown files", "*.md"),
                ("PDF files", "*.pdf"),
                ("All files", "*.*"),
            ],
        )
        self._dsa_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 14))

        # ─ bottom button row ─
        btn_row = ttk.Frame(root_pad)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(
            btn_row,
            text="💾  Save & Close",
            style="Save.TButton",
            command=self._save,
        ).pack(side=tk.RIGHT)
        ttk.Label(
            btn_row,
            text="Paths are saved relative to the current working directory when possible.",
            style="Info.TLabel",
        ).pack(side=tk.LEFT)

    # ── populate from config ──────────────────────────────────────────────────

    def _populate(self) -> None:
        ingest = self._cfg.get("ingest", {})
        self._proj_frame.set_paths(ingest.get("project_dirs", []))
        # DSA: combine dsa_dirs and dsa_files (if present)
        dsa_entries: list[str] = list(ingest.get("dsa_dirs", []))
        dsa_entries += ingest.get("dsa_files", [])
        self._dsa_frame.set_paths(dsa_entries)

    # ── reload when config file changes ──────────────────────────────────────

    def _browse_config(self) -> None:
        path = filedialog.askopenfilename(
            title="Select config file",
            initialdir=str(_ROOT),
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        self._config_path = Path(path)
        self._cfg_var.set(str(self._config_path))
        self._cfg = _load(self._config_path)
        self._populate()
        self.title(f"RAG Agent — {self._config_path.name}")

    # ── save ──────────────────────────────────────────────────────────────────

    def _save(self) -> None:
        ingest = self._cfg.setdefault("ingest", {})

        proj_paths = self._proj_frame.get_paths()
        dsa_paths  = self._dsa_frame.get_paths()

        # Split DSA list into dirs vs files by checking the actual filesystem
        dsa_dirs:  list[str] = []
        dsa_files: list[str] = []
        for p in dsa_paths:
            resolved = Path(p)
            if not resolved.is_absolute():
                resolved = _ROOT / p
            if resolved.is_dir():
                dsa_dirs.append(p)
            else:
                dsa_files.append(p)

        ingest["project_dirs"] = proj_paths
        ingest["dsa_dirs"]     = dsa_dirs

        # Only write dsa_files key if there are file entries (keeps config clean)
        if dsa_files:
            ingest["dsa_files"] = dsa_files
        elif "dsa_files" in ingest:
            del ingest["dsa_files"]

        _save(self._config_path, self._cfg)
        messagebox.showinfo(
            "Saved",
            f"Configuration saved to:\n{self._config_path}\n\n"
            f"Project dirs : {len(proj_paths)}\n"
            f"DSA dirs     : {len(dsa_dirs)}\n"
            f"DSA files    : {len(dsa_files)}",
        )
        self.destroy()

    # ── center on screen ──────────────────────────────────────────────────────

    def _center(self) -> None:
        self.update_idletasks()
        w, h = 680, 560
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x = (sw - w) // 2
        y = (sh - h) // 2
        self.geometry(f"{w}x{h}+{x}+{y}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry-point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive RAG path configuration wizard")
    parser.add_argument(
        "--config",
        default=str(_DEFAULT_CONFIG),
        help="Path to config.local.json (default: config.local.json in project root)",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()

    app = ConfigWizard(config_path)
    app.mainloop()


if __name__ == "__main__":
    main()
