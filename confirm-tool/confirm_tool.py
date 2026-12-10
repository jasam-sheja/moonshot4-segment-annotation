#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
confirm_tool.py — manual confirmation GUI for avatar_sessions.csv

Reads the session list (file, closed, opened, identity), lets you click a
row to load its video, and shows the session span highlighted on a
zoomable trackbar/timeline. You can:

  * drag the green span handles (or press [ / ]) to adjust closed/opened
  * type closed/opened (seconds or HH:MM:SS) and identity in the
    properties panel
  * add rows (button, N, or right-drag a region on the timeline)
  * delete rows (button or Delete key; reversible with Restore)
  * play/loop the session, scrub the timeline, zoom (mouse wheel) and
    pan (middle-drag) the timeline
  * save the confirmed list back to CSV (Ctrl+S)

Times in the CSV are stride-30 sample indexes (integer seconds at 30 fps);
blank means "starts at 0" (closed) or "video ends mid-session" (opened).

Run (GVS conda env):
    /home/alsherfawi/miniforge3/envs/GVS/bin/python confirm_tool.py
    confirm_tool.py --csv /path/to/list.csv
    confirm_tool.py --selftest      # headless smoke test, no interaction

Layout:
    Avatar/scripts/confirm-tool/confirm_tool.py
    default CSV: <Avatar>/avatar_sessions.csv   (overridable with --csv)
    the 4 structurally-truncated recordings are transparently played from
    .ai/data/recovered/<key>.mp4 (identical frame indexing).
"""
from __future__ import annotations

import argparse
import csv
import contextlib
import os
import re
import sys
import time
import tempfile
import webbrowser
from pathlib import Path
from i18n import JA, HELP_JA, translate
from ui_fonts import configure_fonts
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))  # .../Avatar
DEFAULT_CSV = os.path.join(ROOT, "avatar_sessions.csv")
RECOVERED_DIR = os.path.join(ROOT, ".ai", "data", "recovered")

VIDEO_W, VIDEO_H = 640, 360      # display size of the video canvas
THUMB_W, THUMB_H = VIDEO_W // 2, VIDEO_H // 2   # boundary-frame previews
TL_H = 64                        # timeline canvas height
TICK_STEPS = [5, 10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def parse_time(s: str):
    """'1234' -> 1234, '1:23:45' -> 5025, '' -> None. Raises ValueError."""
    s = (s or "").strip()
    if s == "":
        return None
    m = re.match(r"^(\d+):(\d{1,2}):(\d{1,2})$", s)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    v = float(s)
    if not v.is_integer():
        raise ValueError("use whole seconds or H:MM:SS")
    return int(v)


def fmt_time(t) -> str:
    if t is None:
        return "EOF"
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def file_to_key(file: str) -> str:
    """'avatar/2026-06-15/left/stream-000.mp4' -> '2026-06-15_left_000'."""
    parts = file.replace("\\", "/").split("/")
    if len(parts) >= 3 and parts[-1].startswith("stream-"):
        d, cam, name = parts[-3:]
        return f"{d}_{cam}_{Path(name).stem.removeprefix('stream-')}"
    return Path(parts[-1]).stem


def identity_num(ident: str) -> int:
    m = re.search(r"#(\d+)$", ident or "")
    return int(m.group(1)) if m else 0


def suggest_identity(rows, file: str) -> str:
    n = max((identity_num(r["identity"]) for r in rows if r["file"] == file),
            default=0) + 1
    return f"{file_to_key(file)}#{n}"


def load_csv(path: str):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"file", "closed", "opened", "identity"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain file, closed, opened, identity")
        for r in reader:
            if any(r.get(k) is None for k in required):
                raise ValueError(f"Incomplete CSV row at line {reader.line_num}")
            closed = r["closed"].strip()
            opened = r["opened"].strip()
            rows.append(dict(
                file=r["file"].strip(),
                closed=None if closed == "" else int(closed),
                opened=None if opened == "" else int(opened),
                identity=r["identity"].strip(),
                status="orig",
                pre_status=None,
                orig=(None if closed == "" else int(closed),
                      None if opened == "" else int(opened),
                      r["identity"].strip()),
            ))
    return rows


def row_sort_key(r):
    return (r["file"], r["closed"] if r["closed"] is not None else 0,
            identity_num(r["identity"]), r["identity"])


def save_csv(path: str, rows):
    rows = [r for r in rows if r["status"] != "deleted"]
    rows = sorted(rows, key=row_sort_key)
    # Write in the same directory, then replace only after a successful write.
    target = os.path.abspath(path)
    fd, tmp = tempfile.mkstemp(prefix=".sessions-", suffix=".tmp", dir=os.path.dirname(target))
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "closed", "opened", "identity"])
            for r in rows:
                w.writerow([r["file"],
                            "" if r["closed"] is None else r["closed"],
                            "" if r["opened"] is None else r["opened"],
                            r["identity"]])
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return len(rows)


@contextlib.contextmanager
def _quiet_stderr():
    """Temporarily silence stderr (ffmpeg prints 'moov atom not found'
    when probing the 4 structurally truncated originals)."""
    try:
        fd = sys.stderr.fileno()
        saved = os.dup(fd)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, fd)
        os.close(devnull)
    except (AttributeError, OSError, ValueError):
        yield
        return
    try:
        yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)


def resolve_video(file: str, dataset_root=None):
    """Return (path, kind) playable for a CSV file entry, else (None, None)."""
    with _quiet_stderr():
        base = dataset_root or ROOT
        orig = os.path.join(base, file.replace("\\", os.sep).replace("/", os.sep))
        if os.path.exists(orig):
            cap = cv2.VideoCapture(orig)
            if cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 10:
                cap.release()
                return orig, "original"
            cap.release()
        rec = os.path.join(base, ".ai", "data", "recovered", file_to_key(file) + ".mp4")
        if os.path.exists(rec):
            cap = cv2.VideoCapture(rec)
            if cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 10:
                cap.release()
                return rec, "recovered"
            cap.release()
    return None, None


# --------------------------------------------------------------------------
# application
# --------------------------------------------------------------------------

class ConfirmApp:
    def __init__(self, root: tk.Tk, csv_path: str, selftest: bool = False, lang="en", dataset_root=None):
        self.root = root
        self.font_family = configure_fonts(root)
        self.csv_path = os.path.abspath(csv_path)
        self.is_selftest = selftest
        self.lang = lang
        self.explicit_root = dataset_root is not None
        self.dataset_root = os.path.abspath(dataset_root or os.path.dirname(self.csv_path))
        self._scrub = self._rubber = None
        self._pan_x = self._pan_v0 = 0
        self._play_job = None
        self._static_widgets = []
        self.dirty = False

        self.rows: list[dict] = load_csv(self.csv_path)
        self.rows_by_id: dict[str, dict] = {}

        self.cap = None
        self.cap_thumb = None   # 2nd capture: boundary-frame previews only
        self.current_file: str | None = None
        self.current_path: str | None = None
        self.current_kind: str | None = None
        self.dur = 0.0        # seconds
        self.fps = 30.0
        self.playhead = 0.0   # seconds
        self.playing = False
        self.loop = True
        self._imgtk = None
        self._thumb_imgs: dict[str, object] = {}
        self._thumb_last: dict[str, float] = {"closed": 0.0, "opened": 0.0}
        self._view_anchor_cache = (None, 0.0)
        self._view_restore_job = None
        self._flash_job = None

        # timeline view window (seconds), default = full video
        self.view0, self.view1 = 0.0, 1.0

        self._build_menu()
        self._build_topbar()
        self._build_statusbar()
        self._build_panes()
        self._capture_static_widgets()
        self._bind_keys()
        self.root.title(self.tr("Avatar session confirmer"))
        self._rebuild_rows()
        self.tl.bind("<Configure>", lambda e: self._draw_timeline())
        self.root.after_idle(self._initial_sash)

        if selftest:
            self.root.geometry("+2000+2000")  # off-screen for smoke test

    # ------------------------------------------------------------------ UI

    def _initial_sash(self):
        width = self.paned.winfo_width()
        if width > 500:
            self.paned.sashpos(0, max(280, width - 760))

    def tr(self, key, **kwargs):
        return translate(self.lang, key, **kwargs)

    def _capture_static_widgets(self):
        reverse = {v: k for k, v in JA.items()}
        def walk(parent):
            for w in parent.winfo_children():
                if isinstance(w, (ttk.Button, ttk.Checkbutton, ttk.Label, ttk.LabelFrame)):
                    if w not in (self.btn_play, self.lbl_csv, self.lbl_status_l,
                                 self.lbl_status_r, self.lbl_time,
                                 self.lbl_thumb_closed, self.lbl_thumb_opened):
                        label = str(w.cget("text"))
                        key = reverse.get(label, label) if self.lang == "ja" else label
                        if key in JA:
                            self._static_widgets.append((w, key))
                walk(w)
        walk(self.root)

    def set_language(self, lang):
        if lang == self.lang:
            return
        self.lang = lang
        self.root.title(self.tr("Avatar session confirmer"))
        self._build_menu()
        for widget, key in self._static_widgets:
            widget.configure(text=self.tr(key))
        for col in self.tree["columns"]:
            self.tree.heading(col, text=self.tr(col))
        for rid in self.tree.get_children():
            self.tree.item(rid, values=self._row_values(self.rows_by_id[rid]))
        self.btn_play.configure(text=self.tr("Pause" if self.playing else "Play"))
        self.vcan.itemconfigure("placeholder", text=self.tr("Select a row to load the video"))
        self._update_thumbs(force=True)
        self._update_counts()
        self._status(self.tr("Language changed"))

    def open_manual(self):
        name = "ja.html" if self.lang == "ja" else "en.html"
        webbrowser.open((Path(SCRIPT_DIR) / "manual" / name).as_uri())

    def _build_menu(self):
        mb = tk.Menu(self.root, font="TkMenuFont")
        fm = tk.Menu(mb, tearoff=0, font="TkMenuFont")
        fm.add_command(label=self.tr("Open CSV…"), accelerator="Ctrl+O",
                       command=self.open_csv)
        fm.add_command(label=self.tr("Save"), accelerator="Ctrl+S", command=lambda: self.save_csv())
        fm.add_command(label=self.tr("Save As…"), accelerator="Ctrl+Shift+S",
                       command=lambda: self.save_csv(ask_path=True))
        fm.add_separator()
        fm.add_command(label=self.tr("Quit"), accelerator="Ctrl+Q",
                       command=self._on_close)
        mb.add_cascade(label=self.tr("File"), menu=fm)
        hm = tk.Menu(mb, tearoff=0, font="TkMenuFont")
        hm.add_command(label=self.tr("Keyboard shortcuts"), accelerator="?",
                       command=self.show_help)
        hm.add_command(label=self.tr("User manual"), command=self.open_manual)
        mb.add_cascade(label=self.tr("Help"), menu=hm)
        lm = tk.Menu(mb, tearoff=0, font="TkMenuFont")
        lm.add_command(label="English", command=lambda: self.set_language("en"))
        lm.add_command(label="日本語", command=lambda: self.set_language("ja"))
        mb.add_cascade(label=self.tr("Language"), menu=lm)
        old = self.root.nametowidget(self.root.cget("menu")) if self.root.cget("menu") else None
        self.root.config(menu=mb)
        if old is not None:
            old.destroy()

    def _build_topbar(self):
        bar = ttk.Frame(self.root, padding=(8, 4))
        bar.pack(side="top", fill="x")
        ttk.Button(bar, text=self.tr("Open CSV…"), command=self.open_csv).pack(side="left")
        self.lbl_csv = ttk.Label(bar, text=os.path.basename(self.csv_path),
                                 foreground="#555")
        self.lbl_csv.pack(side="left", padx=8)
        self.lbl_csv.bind("<Enter>", lambda e: self._status(self.csv_path))

        self.only_cur = tk.BooleanVar(value=False)
        self.only_cur.trace_add("write", lambda *a: self._apply_filter())
        self.only_changed = tk.BooleanVar(value=False)
        self.only_changed.trace_add("write", lambda *a: self._apply_filter())
        ttk.Checkbutton(bar, text=self.tr("current video only"),
                        variable=self.only_cur).pack(side="left", padx=(12, 4))
        ttk.Checkbutton(bar, text=self.tr("changes only"),
                        variable=self.only_changed).pack(side="left", padx=4)
        ttk.Label(bar, text=self.tr("Filter:")).pack(side="left", padx=(16, 4))
        self.filter_var = tk.StringVar()
        self.filter_var.trace_add("write", lambda *a: self._apply_filter())
        ent = ttk.Entry(bar, textvariable=self.filter_var, width=28)
        ent.pack(side="left")
        self.filter_entry = ent
        ent.bind("<FocusIn>", lambda e: e.widget.select_range(0, "end"))

    def _build_panes(self):
        paned = ttk.PanedWindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=4, pady=(0, 2))

        # ---------------- left: table
        left = ttk.Frame(paned)
        paned.add(left, weight=1)

        cols = ("file", "closed", "opened", "dur", "identity", "state")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=12)
        for c, w, anchor in (("file", 250, "w"), ("closed", 70, "e"),
                             ("opened", 70, "e"), ("dur", 85, "e"),
                             ("identity", 170, "w"), ("state", 70, "w")):
            self.tree.heading(c, text=self.tr(c))
            self.tree.column(c, width=w, anchor=anchor, stretch=(c == "file"))
        vsb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.tag_configure("edited", background="#fff3bf")
        self.tree.tag_configure("added", background="#d3f9d8")
        self.tree.tag_configure("deleted", background="#e9ecef",
                                font=(self.font_family, 9, "overstrike"))
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # the action row claims the bottom strip FIRST, then tree + scrollbar
        # fill the rest (pack order matters for the frame's requested size)
        btns = ttk.Frame(left, padding=(0, 4))
        btns.pack(side="bottom", fill="x")
        ttk.Button(btns, text=self.tr("< Prev"), command=lambda: self._step_row(-1)).pack(side="left")
        ttk.Button(btns, text=self.tr("Next >"), command=lambda: self._step_row(1)).pack(side="left", padx=4)
        ttk.Button(btns, text=self.tr("+ Add @ playhead"), command=lambda: self._add_row()).pack(side="left", padx=(12, 4))
        ttk.Button(btns, text=self.tr("Delete row"), command=self._delete_row).pack(side="left")
        ttk.Button(btns, text=self.tr("Restore"), command=self._restore_row).pack(side="left", padx=4)
        ttk.Button(btns, text=self.tr("Save (Ctrl+S)"), command=lambda: self.save_csv()).pack(side="right")

        hsb = ttk.Scrollbar(left, orient="horizontal", command=self.tree.xview)
        self.tree.configure(xscrollcommand=hsb.set)
        hsb.pack(side="bottom", fill="x")
        vsb.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)

        # ---------------- right: video + timeline + props
        right_outer = ttk.Frame(paned)
        paned.add(right_outer, weight=1)
        self.paned = paned
        # Keep controls accessible on laptops and high-DPI Windows displays.
        scroll_canvas = tk.Canvas(right_outer, width=730, highlightthickness=0, borderwidth=0)
        scrollbar = ttk.Scrollbar(right_outer, orient="vertical", command=scroll_canvas.yview)
        horizontal = ttk.Scrollbar(right_outer, orient="horizontal", command=scroll_canvas.xview)
        scroll_canvas.configure(yscrollcommand=scrollbar.set, xscrollcommand=horizontal.set)
        horizontal.pack(side="bottom", fill="x")
        scrollbar.pack(side="right", fill="y")
        scroll_canvas.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(scroll_canvas)
        inner = scroll_canvas.create_window((0, 0), window=right, anchor="nw")
        right.bind("<Configure>", lambda e: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.bind("<Configure>", lambda e: scroll_canvas.itemconfigure(inner, width=max(e.width, right.winfo_reqwidth())))

        self.vcan = tk.Canvas(right, width=VIDEO_W, height=VIDEO_H,
                              bg="black", highlightthickness=0)
        self.vcan.pack(fill="x", padx=(0, 0))
        self.vcan_text = self.vcan.create_text(
            VIDEO_W // 2, VIDEO_H // 2,
            text=self.tr("Select a row to load the video"), fill="#888",
            font=(self.font_family, 12), tags="placeholder")

        self.tl = tk.Canvas(right, height=TL_H, bg="#1b1b1b", highlightthickness=0)
        self.tl.pack(fill="x")
        self.tl.bind("<ButtonPress-1>", self._tl_press)
        self.tl.bind("<B1-Motion>", self._tl_b1_move)
        self.tl.bind("<ButtonRelease-1>", self._tl_b1_release)
        self.tl.bind("<ButtonPress-3>", self._tl_rpress)
        self.tl.bind("<B3-Motion>", self._tl_rmove)
        self.tl.bind("<ButtonRelease-3>", self._tl_rrelease)
        self.tl.bind("<ButtonPress-2>", self._tl_pan_start)
        self.tl.bind("<B2-Motion>", self._tl_pan)
        self.tl.bind("<ButtonRelease-2>", lambda e: None)
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.tl.bind(ev, self._tl_zoom)
        # keep X11 middle-button pane menu off
        # ButtonPress-2 is already bound to the pan-start handler.

        ctrl = ttk.Frame(right, padding=(0, 2))
        ctrl.pack(fill="x")
        c1 = ttk.Frame(ctrl)
        c1.pack(fill="x", pady=1)
        ttk.Button(c1, text=self.tr("<= Closed"), command=self._jump_closed).pack(side="left")
        ttk.Button(c1, text=self.tr("= Closed"),
                   command=self._set_closed_here).pack(side="left", padx=(2, 10))
        self.btn_play = ttk.Button(c1, text=self.tr("Play"), width=10, command=self._toggle_play)
        self.btn_play.pack(side="left", padx=4)
        self.loop_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(c1, text=self.tr("Loop span"), variable=self.loop_var).pack(side="left", padx=4)
        ttk.Button(c1, text=self.tr("Opened >="), command=self._jump_opened).pack(side="left")
        ttk.Button(c1, text=self.tr("= Opened"),
                   command=self._set_opened_here).pack(side="left", padx=2)
        ttk.Button(c1, text=self.tr("Reset"), command=self._reset_row).pack(side="right", padx=2)
        c2 = ttk.Frame(ctrl)
        c2.pack(fill="x", pady=1)
        ttk.Button(c2, text=self.tr("-1 s"), command=lambda: self._seek(self.playhead - 1)).pack(side="left", padx=2)
        ttk.Button(c2, text=self.tr("+1 s"), command=lambda: self._seek(self.playhead + 1)).pack(side="left", padx=2)
        ttk.Button(c2, text=self.tr("-1 f"), command=lambda: self._seek(self.playhead - 1 / self.fps)).pack(side="left", padx=2)
        ttk.Button(c2, text=self.tr("+1 f"), command=lambda: self._seek(self.playhead + 1 / self.fps)).pack(side="left", padx=2)
        ttk.Button(c2, text=self.tr("Fit video"), command=self._fit_view).pack(side="left", padx=(10, 2))
        self.lbl_time = ttk.Label(c2, text="- / -", width=21, anchor="e")
        self.lbl_time.pack(side="right")

        # boundary-frame previews with dedicated +/-1 s buttons under each
        bf = ttk.LabelFrame(right, text=self.tr("  Boundary frames "), padding=6)
        bf.pack(fill="x", pady=(3, 0))
        bcell = ttk.Frame(bf)
        bcell.pack(fill="x")
        for which in ("closed", "opened"):
            cell = ttk.Frame(bcell)
            cell.pack(side="left", padx=(0, 18))
            lbl = ttk.Label(cell, text=self.tr(which), anchor="center")
            setattr(self, f"lbl_thumb_{which}", lbl)
            lbl.pack(fill="x")
            cv = tk.Canvas(cell, width=THUMB_W, height=THUMB_H,
                           bg="#000", highlightthickness=0)
            setattr(self, f"thumb_{which}", cv)
            cv.pack(pady=(1, 2))
            cv.create_text(THUMB_W // 2, THUMB_H // 2, text="-",
                           fill="#555", font=(self.font_family, 10))
            brow = ttk.Frame(cell)
            brow.pack()
            ttk.Button(brow, text=self.tr("-1 s"), width=5,
                       command=lambda w=which, d=-1: self._thumb_nudge(w, d)).pack(side="left")
            ttk.Button(brow, text=self.tr("+1 s"), width=5,
                       command=lambda w=which, d=1: self._thumb_nudge(w, d)).pack(
                side="left", padx=(4, 0))

        props = ttk.LabelFrame(right, text=self.tr("  Session properties "), padding=6)
        props.pack(fill="x", pady=(2, 0))
        pr0 = ttk.Frame(props)
        pr0.pack(fill="x")
        ttk.Label(pr0, text=self.tr("Closed:")).pack(side="left")
        self.ent_closed = ttk.Entry(pr0, width=10)
        self.ent_closed.pack(side="left", padx=(2, 10))
        ttk.Label(pr0, text=self.tr("Opened:")).pack(side="left")
        self.ent_opened = ttk.Entry(pr0, width=10)
        self.ent_opened.pack(side="left", padx=(2, 10))
        self.btn_apply = ttk.Button(pr0, text=self.tr("Apply"), command=self._apply_props)
        self.btn_apply.pack(side="left")
        pr1 = ttk.Frame(props)
        pr1.pack(fill="x")
        ttk.Label(pr1, text=self.tr("Identity:")).pack(side="left")
        self.cmb_identity = ttk.Combobox(pr1, width=26)
        self.cmb_identity.pack(side="left", padx=(2, 4))
        for e in (self.ent_closed, self.ent_opened, self.cmb_identity):
            e.bind("<Return>", lambda ev: self._apply_props())
        ttk.Label(props, foreground="#777",
                  text=self.tr("closed/opened: seconds or H:MM:SS; blank opened = EOF")
                  ).pack(anchor="w", pady=(4, 0))

    def _build_statusbar(self):
        sb = ttk.Frame(self.root, relief="sunken")
        sb.pack(side="bottom", fill="x")
        self.lbl_status_l = ttk.Label(sb, text="", padding=(6, 1))
        self.lbl_status_l.pack(side="left")
        self.lbl_status_r = ttk.Label(sb, text="", padding=(6, 1), foreground="#555")
        self.lbl_status_r.pack(side="right")

    def _guard(self, event):
        """Return True when the event should be ignored (typing in a
        widget, or activating a button with space)."""
        w = self.root.focus_displayof()
        if w is None:
            return False
        try:
            cls = str(w.winfo_class())
        except tk.TclError:
            return False
        if cls in ("Entry", "TEntry", "TCombobox", "Text", "Listbox"):
            return True
        if getattr(event, "keysym", "") == "space" and cls in ("Button", "TButton",
                                                              "TCheckbutton"):
            return True
        # let the tree's own Up/Down navigation work when it has focus
        if cls in ("Treeview",) and getattr(event, "keysym", "") in ("Up", "Down"):
            return True
        return False

    def _k(self, event, fn):
        if not self._guard(event):
            fn(event)
        return "break" if not self._guard(event) else None

    def _bind_keys(self):
        r = self.root
        r.bind("<space>", lambda e: self._k(e, self._toggle_play))
        r.bind("<Left>", lambda e: self._k(e, lambda ev: self._seek(
            self.playhead - (1 if ev.state & 0x1 else 1 / self.fps))))
        r.bind("<Right>", lambda e: self._k(e, lambda ev: self._seek(
            self.playhead + (1 if ev.state & 0x1 else 1 / self.fps))))
        r.bind("<Home>", lambda e: self._k(e, self._jump_closed))
        r.bind("<End>", lambda e: self._k(e, self._jump_opened))
        r.bind("<Up>", lambda e: self._k(e, lambda ev: self._step_row(-1)))
        r.bind("<Down>", lambda e: self._k(e, lambda ev: self._step_row(1)))
        r.bind("[", lambda e: self._k(e, self._nudge_closed))
        r.bind("]", lambda e: self._k(e, self._nudge_opened))
        r.bind("<braceleft>", lambda e: self._k(e, self._nudge_closed))
        r.bind("<braceright>", lambda e: self._k(e, self._nudge_opened))
        r.bind("R", lambda e: self._k(e, lambda ev: self._restore_row()))
        r.bind("F", lambda e: self._k(e, lambda ev: self.filter_entry.focus_set()))
        r.bind("n", lambda e: self._k(e, lambda ev: self._add_row()))
        r.bind("N", lambda e: self._k(e, lambda ev: self._add_row()))
        r.bind("<Delete>", lambda e: self._k(e, lambda ev: self._delete_row()))
        r.bind("<BackSpace>", lambda e: self._k(e, lambda ev: self._delete_row()))
        r.bind("r", lambda e: self._k(e, lambda ev: self._restore_row()))
        r.bind("f", lambda e: self._k(e, lambda ev: self.filter_entry.focus_set()))
        r.bind("<Control-s>", lambda e: self.save_csv())
        r.bind("<Control-S>", lambda e: self.save_csv(ask_path=True))
        r.bind("<Control-o>", lambda e: self.open_csv())
        r.bind("<Control-q>", lambda e: self._on_close())
        r.bind("?", lambda e: self._k(e, self.show_help))
        r.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------ row table

    def _row_height(self):
        for rid in self.tree.get_children():
            bb = self.tree.bbox(rid)
            if bb and bb[3] > 4:
                return bb[3]
        return 20

    def _view_anchor_live(self):
        """(row dict, y-offset px of that row's top below the viewport top,
        is_at_list_top) for the row the user is currently looking at (the
        selected row, else the topmost visible one). Row-uniform math via
        yview(): offset = (row_index - yview_top * n_rows) * row_height."""
        kids = self.tree.get_children()
        if not kids:
            return None, 0.0, True
        try:
            top_frac = float(self.tree.yview()[0])
        except (tk.TclError, ValueError, IndexError):
            return None, 0.0, True
        h = self._row_height()
        for rid in self.tree.selection():
            if self.tree.exists(rid) and rid in kids:
                idx = kids.index(rid)
                off = (idx - top_frac * len(kids)) * h
                if off >= -h:          # at/above the top edge: good enough
                    return self.rows_by_id.get(rid), max(0.0, off), idx == 0
        for i, rid in enumerate(kids):
            if self.tree.bbox(rid):
                off = (i - top_frac * len(kids)) * h
                return self.rows_by_id.get(rid), max(0.0, off), i == 0
        return None, 0.0, True

    def _view_anchor(self):
        row, off, at_top = self._view_anchor_live()
        cache_row, cache_off = self._view_anchor_cache
        cached_ok = cache_row is not None and any(
            v is cache_row for v in self.rows_by_id.values())
        # Keep a previously remembered row only when the view is genuinely
        # at the top of the list (content moved, not the user's scroll):
        # the list shrank to fit the window, or was filtered to zero rows,
        # and is then expanded again - the user should come back to where
        # they were reviewing. An explicit selection or a scrolled view
        # always wins over the cache.
        if cached_ok and (row is None or (at_top and not self.tree.selection())):
            return cache_row, cache_off
        if row is not None:
            self._view_anchor_cache = (row, off)
        return row, off

    def _restore_view(self, anchor, visible):
        """After a rebuild, scroll back to the remembered row/offset so the
        list does not jump to the top. Selection is intentionally NOT
        restored: selection_set would fire <<TreeviewSelect>> and reload /
        re-seek the video."""
        row, off = anchor
        if row is None or not visible:
            return
        idx = None
        for i, k in enumerate(visible):
            if self.rows_by_id.get(k) is row:
                idx = i
                break
        if idx is None:
            return
        # Defer to idle: right after a mass insert the widget may not have
        # its final size yet, and see() would clamp the scroll to the top.
        if self._view_restore_job is not None:
            try:
                self.root.after_cancel(self._view_restore_job)
            except tk.TclError:
                pass
        n = len(visible)

        def do_restore():
            self._view_restore_job = None
            if self.tree.exists(visible[idx]) \
                    and self.rows_by_id.get(visible[idx]) is row:
                # see() alone is not enough: it leaves an already-visible
                # item where it is. Move the view to the remembered offset.
                h = self._row_height() or 20
                frac = (idx - off / h) / n
                self.tree.yview_moveto(max(0.0, min(1.0, frac)))

        self._view_restore_job = self.root.after_idle(do_restore)

    def _rebuild_rows(self):
        anchor = self._view_anchor()
        self.tree.delete(*self.tree.get_children())
        self.rows_by_id = {}
        for i, r in enumerate(self.rows):
            rid = self.tree.insert("", "end", iid=f"r{i}",
                                   values=self._row_values(r), tags=(r["status"],))
            self.rows_by_id[rid] = r
        self._apply_filter(anchor)
        self._update_counts()

    def _row_values(self, r):
        dur = "?" if r["opened"] is None else r["opened"] - (r["closed"] or 0)
        return (r["file"], self.tr("Start") if r["closed"] is None else fmt_time(r["closed"]),
                self.tr("EOF") if r["opened"] is None else fmt_time(r["opened"]), dur,
                r["identity"], self.tr(r["status"]) if r["status"] != "orig" else "")

    def _refresh_row(self, r):
        rid = next((k for k, v in self.rows_by_id.items() if v is r), None)
        if rid and self.tree.exists(rid):
            self.tree.item(rid, values=self._row_values(r), tags=(r["status"],))

    def _apply_filter(self, anchor=None):
        if anchor is None:
            anchor = self._view_anchor()
        q = self.filter_var.get().strip().lower()
        cur = self.current_file
        visible = []
        for rid, r in self.rows_by_id.items():
            if self.only_cur.get() and r["file"] != cur:
                continue
            if self.only_changed.get() and r["status"] == "orig":
                continue
            if q and q not in r["file"].lower() and q not in r["identity"].lower():
                continue
            visible.append(rid)
        self.tree.delete(*self.tree.get_children())
        for rid in visible:
            r = self.rows_by_id[rid]
            self.tree.insert("", "end", iid=rid,
                             values=self._row_values(r), tags=(r["status"],))
        self._restore_view(anchor, visible)
        self._update_counts()

    def _selected_row(self):
        sel = self.tree.selection()
        if not sel:
            return None
        return self.rows_by_id.get(sel[0])

    def _select_row(self, r):
        for rid, v in self.rows_by_id.items():
            if v is r and self.tree.exists(rid):
                self.tree.selection_set(rid)
                self.tree.see(rid)
                return

    def _step_row(self, d):
        items = self.tree.get_children()
        if not items:
            return
        sel = self.tree.selection()
        if sel and sel[0] in items:
            i = min(max(0, items.index(sel[0]) + d), len(items) - 1)
        else:
            i = 0
        self.tree.selection_set(items[i])   # <<TreeviewSelect>> loads the row
        self.tree.see(items[i])

    def _on_tree_select(self, event):
        r = self._selected_row()
        if r is None:
            return
        if r["file"] != self.current_file:
            self._load_video(r["file"])
        self._seek(r["closed"] if r["closed"] is not None else 0.0)
        self._sync_props(r)
        self._fit_span_view(r)
        self._draw_timeline()
        self._update_thumbs(force=True)

    # --------------------------------------------------------------- video

    def _release_cap_thumb(self):
        if self.cap_thumb is not None:
            self.cap_thumb.release()
            self.cap_thumb = None
        self._thumb_imgs.clear()

    def _load_video(self, file: str):
        self._stop_play()
        self._release_cap_thumb()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.current_file = None
        self.current_path = self.current_kind = None
        self.dur = self.playhead = 0.0
        self.view0, self.view1 = 0.0, 1.0
        self.vcan.delete("frame")
        self._update_playhead_ui()
        path, kind = resolve_video(file, self.dataset_root)
        if path is None:
            messagebox.showerror(self.tr("Video not found"),
                                 self.tr("missing_video", file=file))
            return
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror(self.tr("Video error"), self.tr("video_open_error", path=path))
            return
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if n < 10 or not (20.0 < fps < 40.0):
            cap.release()
            messagebox.showerror(self.tr("Video error"),
                                 self.tr("metadata_error", path=path, n=n, fps=fps))
            return
        self.cap = cap
        self.cap_thumb = cv2.VideoCapture(path)
        if not self.cap_thumb.isOpened():
            self.cap_thumb.release()
            self.cap_thumb = None
        self.current_path = path
        self.current_kind = kind
        self.current_file = file
        self.dur = n / fps
        self.fps = fps
        self.playhead = 0.0
        self.view0, self.view1 = 0.0, self.dur
        self.vcan.delete("frame")
        self._update_counts()
        note = self.tr(" (recovered copy)") if kind == "recovered" else ""
        self._status(self.tr("loaded_video", file=file, note=note, duration=fmt_time(int(self.dur)), fps=fps))

    def _show_frame(self, frame):
        frame = cv2.resize(frame, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self._imgtk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.vcan.delete("frame")
        self.vcan.create_image(0, 0, anchor="nw", image=self._imgtk, tags="frame")

    def _seek(self, t: float):
        if self.cap is None:
            return
        idx = max(0, min(int(round(float(t) * self.fps)),
                         int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if ok:
            self._show_frame(frame)
            self.playhead = max(0, self.cap.get(cv2.CAP_PROP_POS_FRAMES) - 1) / self.fps
        self._update_playhead_ui()

    # ------------------------------------------------ boundary-frame thumbs

    def _thumb_nudge(self, which: str, d: int):
        if which == "closed":
            self._nudge_closed_by(d)
        else:
            self._nudge_opened_by(d)

    def _update_thumbs(self, force: bool = False, which: str | None = None):
        """Refresh the closed/opened frame previews.

        With `which` set, that side is updated immediately (discrete edits).
        Without it, both sides refresh but are throttled (continuous drags).
        """
        sides = (which,) if which is not None else ("closed", "opened")
        for w in sides:
            if which is None and not force:
                now = time.time()
                if now - self._thumb_last[w] < 0.12:
                    continue
            self._thumb_last[w] = time.time()
            self._draw_thumb(w)

    def _draw_thumb(self, which: str):
        canvas = getattr(self, f"thumb_{which}")
        lbl = getattr(self, f"lbl_thumb_{which}")
        canvas.delete("all")
        row = self._selected_row()
        if row is None or self.cap_thumb is None or self.dur <= 0:
            canvas.create_text(THUMB_W // 2, THUMB_H // 2, text="-",
                               fill="#555", font=(self.font_family, 10))
            lbl.config(text=self.tr(which))
            return
        t = row[which]
        if t is None:
            t = (max(0.0, self.dur - 1 / self.fps) if which == "opened" else 0.0)
            cap = self.tr(" (EOF)" if which == "opened" else " (start)")
        else:
            cap = ""
        frame = None
        try:
            total = int(self.cap_thumb.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            idx = max(0, min(int(round(t * self.fps)), total - 1))
            self.cap_thumb.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = self.cap_thumb.read()
            if not ok:
                frame = None
        except Exception:
            frame = None
        if frame is None:
            canvas.create_text(THUMB_W // 2, THUMB_H // 2, text=self.tr("n/a"),
                               fill="#888", font=(self.font_family, 9))
        else:
            small = cv2.resize(frame, (THUMB_W, THUMB_H),
                               interpolation=cv2.INTER_AREA)
            rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            self._thumb_imgs[which] = ImageTk.PhotoImage(Image.fromarray(rgb))
            canvas.create_image(0, 0, anchor="nw", image=self._thumb_imgs[which])
        lbl.config(text=f"{self.tr(which)}  {fmt_time(int(t))}{cap}")

    # ------------------------------------------------------------ playback

    def _jump_closed(self, event=None):
        row = self._selected_row()
        if row is not None:
            self._seek(row["closed"] or 0)

    def _jump_opened(self, event=None):
        row = self._selected_row()
        if row is not None and self.cap is not None:
            t = row["opened"] if row["opened"] is not None else self.dur
            self._seek(t)

    def _toggle_play(self, event=None):
        if self.cap is None:
            return
        if self.playing:
            self._stop_play()
        else:
            self.playing = True
            self.btn_play.config(text=self.tr("Pause"))
            self._play_job = self.root.after(max(1, round(1000 / self.fps)), self._tick)

    def _stop_play(self):
        self.playing = False
        if self._play_job is not None:
            self.root.after_cancel(self._play_job)
            self._play_job = None
        if hasattr(self, "btn_play"):
            self.btn_play.config(text=self.tr("Play"))

    def _tick(self):
        self._play_job = None
        if not self.playing or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            row = self._selected_row()
            if self.loop_var.get() and row is not None:
                self._seek(row["closed"] or 0)
                self._play_job = self.root.after(max(1, round(1000 / self.fps)), self._tick)
                return
            self._stop_play()
            self._update_playhead_ui()
            return
        self._show_frame(frame)
        self.playhead = max(0, self.cap.get(cv2.CAP_PROP_POS_FRAMES) - 1) / self.fps
        row = self._selected_row()
        if self.loop_var.get() and row is not None:
            closed = row["closed"] if row["closed"] is not None else 0
            end = row["opened"] if row["opened"] is not None else self.dur
            if self.playhead >= min(end, self.dur) - 0.05:
                self._seek(closed)
                self._update_playhead_ui()
                self._play_job = self.root.after(max(1, round(1000 / self.fps)), self._tick)
                return
        if self.playhead >= self.dur - 0.05:
            self._stop_play()
        self._update_playhead_ui()
        if self.playing:
            self._play_job = self.root.after(max(1, round(1000 / self.fps)), self._tick)

    # ------------------------------------------------------------- timeline

    def _tl_x(self, t: float) -> float:
        return 4 + (t - self.view0) / max(self.view1 - self.view0, 1e-9) * (self.tl.winfo_width() - 8)

    def _tl_t(self, x: float) -> float:
        return self.view0 + (x - 4) / max(self.tl.winfo_width() - 8, 1) * (self.view1 - self.view0)

    def _draw_timeline(self):
        c = self.tl
        c.delete("all")
        W = c.winfo_width()
        if W < 50:
            return
        row = self._selected_row()
        # track
        c.create_rectangle(4, 10, W - 4, 30, fill="#333", outline="#555")
        # span
        if row is not None and self.cap is not None:
            closed = row["closed"] if row["closed"] is not None else 0
            opened = row["opened"] if row["opened"] is not None else self.dur
            x0, x1 = self._tl_x(closed), self._tl_x(min(opened, self.dur))
            col = {"orig": "#2e7d32", "edited": "#f9a825", "added": "#1976d2"}.get(
                row["status"], "#c62828")
            if x1 - x0 >= 1:
                c.create_rectangle(x0, 10, x1, 30, fill=col, outline="#a5d6a7")
            # handles
            for x in (x0, x1):
                if 0 <= x <= W:
                    c.create_rectangle(x - 5, 6, x + 5, 34, fill="#fff176",
                                       outline="#33691e", tags="handle")
        # playhead
        px = self._tl_x(self.playhead)
        c.create_line(px, 4, px, 36, fill="white", width=2, tags="playhead")
        # ruler
        W = c.winfo_width()
        step = next((s for s in TICK_STEPS
                     if s / max(self.view1 - self.view0, 1e-9) * (W - 8) >= 80), 14400)
        t0 = int(np.ceil(self.view0 / step) * step)
        t = t0
        while t <= self.view1:
            x = self._tl_x(t)
            if 0 <= x <= W:
                c.create_line(x, 38, x, 46, fill="#888")
                lab = fmt_time(t) if step < 3600 else f"{t // 3600}h{t % 3600 // 60:02d}m"
                c.create_text(x, 54, text=lab, fill="#aaa", font=(self.font_family, 8))
            t += step

    def _fit_span_view(self, row):
        """Zoom the timeline around the span when it is a thin sliver."""
        if row is None or self.dur <= 0:
            return
        closed = row["closed"] if row["closed"] is not None else 0
        opened = row["opened"] if row["opened"] is not None else self.dur
        span = max(opened - closed, 1)
        W = self.tl.winfo_width()
        span_px = span / self.dur * max(W - 8, 1)
        if span_px < 90 and W > 50:
            pad = span * 0.6
            self.view0 = max(0.0, closed - pad)
            self.view1 = min(self.dur, opened + pad)
            if self.view1 - self.view0 < 20:
                mid = (self.view0 + self.view1) / 2
                self.view0, self.view1 = max(0.0, mid - 10), min(self.dur, mid + 10)
        # keep playhead inside the view
        if not (self.view0 <= self.playhead <= self.view1):
            self.view0 = max(0.0, min(self.playhead, self.dur - 10))
            self.view1 = min(self.dur, self.view0 + 10)

    def _fit_view(self):
        if self.dur > 0:
            self.view0, self.view1 = 0.0, self.dur
            self._draw_timeline()

    def _tl_zoom(self, event):
        if self.dur <= 0:
            return
        W = self.tl.winfo_width()
        t_at_mouse = self._tl_t(event.x)
        if event.num == 5 or getattr(event, "delta", 0) < 0:
            factor = 1.5      # zoom out
        else:
            factor = 1 / 1.5  # zoom in
        v0 = t_at_mouse - (t_at_mouse - self.view0) * factor
        v1 = t_at_mouse + (self.view1 - t_at_mouse) * factor
        v0 = max(0.0, v0)
        v1 = min(self.dur, v1)
        if v1 - v0 < 4:       # min window 4 s
            mid = (v0 + v1) / 2
            v0, v1 = max(0.0, mid - 2), min(self.dur, mid + 2)
        if v1 - v0 > self.dur:
            v0, v1 = 0.0, self.dur
        self.view0, self.view1 = v0, v1
        self._draw_timeline()

    def _tl_pan_start(self, event):
        self._pan_x = event.x
        self._pan_v0 = self.view0

    def _tl_pan(self, event):
        if self.dur <= 0:
            return
        W = self.tl.winfo_width()
        dt = (self._pan_x - event.x) / max(W - 8, 1) * (self.view1 - self.view0)
        w = self.view1 - self.view0
        v0 = max(0.0, min(self._pan_v0 + dt, self.dur - w))
        self.view0, self.view1 = v0, v0 + w
        self._draw_timeline()

    # ---- timeline mouse: handles, scrub, right-drag add

    def _tl_handle_at(self, x: float):
        row = self._selected_row()
        if row is None:
            return None
        closed = row["closed"] if row["closed"] is not None else 0
        opened = row["opened"] if row["opened"] is not None else self.dur
        for name, t in (("closed", closed), ("opened", opened)):
            if abs(self._tl_x(t) - x) <= 7:
                return name
        return None

    def _tl_press(self, event):
        self._scrub = None
        row = self._selected_row()
        if row is None or self.cap is None:
            return
        h = self._tl_handle_at(event.x)
        if h is not None:
            self._scrub = ("handle", h)
        else:
            self._scrub = ("seek", event.x)
            self._scrub_marker_x = event.x

    def _tl_b1_move(self, event):
        if self._scrub is None or self.cap is None:
            return
        kind = self._scrub[0]
        if kind == "handle":
            self._set_boundary(self._scrub[1], self._tl_t(event.x))
        elif kind == "seek":
            # live scrub marker; actual seek on release
            self.tl.delete("scrub")
            x = event.x
            self.tl.create_line(x, 4, x, 36, fill="#ff5252", width=1, dash=(3, 2),
                                tags="scrub")
            self.tl.create_text(x, 2, text=fmt_time(int(self._tl_t(x))),
                                fill="#ff8a80", font=(self.font_family, 8), tags="scrub")

    def _tl_b1_release(self, event):
        if self._scrub is None:
            return
        kind = self._scrub[0]
        which = self._scrub[1] if kind == "handle" else None
        self._scrub = None
        self.tl.delete("scrub")
        if kind == "seek":
            self._seek(self._tl_t(event.x))
        if which is not None:
            self._update_thumbs(which=which)   # final value after the drag
        self._draw_timeline()

    def _set_boundary(self, which: str, t: float):
        row = self._selected_row()
        if row is None or self.cap is None:
            return
        t = max(0.0, min(t, self.dur))
        closed = row["closed"]
        opened = row["opened"]
        if which == "closed":
            limit = (opened if opened is not None else self.dur) - 1
            v = max(0, min(int(round(t)), int(limit)))
            if v == closed:
                return
            row["closed"] = v
        else:  # opened
            closed_eff = closed if closed is not None else 0
            if t >= self.dur - 1.0:
                v = None          # drag to the very end -> EOF (blank)
            else:
                v = max(closed_eff + 1, min(int(round(t)), int(self.dur) - 1))
            if v == opened:
                return
            row["opened"] = v
        self._mark_changed(row)
        self.ent_closed.delete(0, "end")
        self.ent_closed.insert(0, "" if row["closed"] is None else str(row["closed"]))
        self.ent_opened.delete(0, "end")
        self.ent_opened.insert(0, "" if row["opened"] is None else str(row["opened"]))
        self._refresh_row(row)
        self._draw_timeline()
        self._update_thumbs()

    def _tl_rpress(self, event):
        self._rubber = (event.x, event.x)
        self._draw_rubber()

    def _tl_rmove(self, event):
        if self._rubber:
            self._rubber = (self._rubber[0], event.x)
            self._draw_rubber()

    def _tl_rrelease(self, event):
        if not self._rubber:
            return
        x0, x1 = sorted((self._rubber[0], event.x))
        self._rubber = None
        self.tl.delete("rubber")
        t0, t1 = int(self._tl_t(x0)), int(self._tl_t(x1))
        if t1 - t0 >= 2:
            self._add_row(closed=t0, opened=min(t1, int(self.dur) - 1))

    def _draw_rubber(self):
        if not self._rubber:
            return
        x0, x1 = sorted(self._rubber)
        self.tl.delete("rubber")
        self.tl.create_rectangle(x0, 8, x1, 32, fill="blue", outline="white",
                                 stipple="gray50", tags="rubber")

    def _update_playhead_ui(self):
        row = self._selected_row()
        end = ""
        if row is not None and row["closed"] is not None:
            opened = row["opened"]
            end = (f"  span {fmt_time(row['closed'])}–"
                   f"{fmt_time(opened if opened is not None else int(self.dur))}")
        self.lbl_time.config(
            text=f"{fmt_time(int(self.playhead))} / {fmt_time(int(self.dur))}")
        if self.cap is not None:
            px = self._tl_x(self.playhead)
            if self.tl.find_withtag("playhead"):
                self.tl.coords("playhead", px, 4, px, 36)
            else:
                self.tl.create_line(px, 4, px, 36, fill="white", width=2, tags="playhead")

    # ------------------------------------------------------------ properties

    def _sync_props(self, row):
        self.ent_closed.delete(0, "end")
        self.ent_closed.insert(0, "" if row["closed"] is None else str(row["closed"]))
        self.ent_opened.delete(0, "end")
        self.ent_opened.insert(0, "" if row["opened"] is None else str(row["opened"]))
        self.cmb_identity.delete(0, "end")
        idents = sorted({r["identity"] for r in self.rows
                         if r["file"] == row["file"]},
                        key=lambda s: (identity_num(s), s))
        self.cmb_identity["values"] = idents
        self.cmb_identity.set(row["identity"])

    def _apply_props(self, event=None):
        row = self._selected_row()
        if row is None:
            return
        try:
            closed = parse_time(self.ent_closed.get())
            opened = parse_time(self.ent_opened.get())
        except (ValueError, OverflowError):
            messagebox.showwarning(self.tr("Invalid time"),
                                   self.tr("Use whole seconds or H:MM:SS."))
            return
        identity = self.cmb_identity.get().strip()
        if not identity:
            messagebox.showwarning(self.tr("Missing identity"), self.tr("Identity must not be empty."))
            return
        if self.cap is None:
            self._status(self.tr("select a row with the video loaded first"))
            return
        if closed is not None:
            closed = max(0, min(closed, int(self.dur) - 1))
        if opened is not None:
            opened = max(1, min(opened, int(self.dur)))
            if closed is not None and opened <= closed:
                opened = closed + 1
        if closed is None and opened is not None and opened == 0:
            opened = None
        if (closed, opened, identity) == (row["closed"], row["opened"], row["identity"]):
            return
        row.update(closed=closed, opened=opened, identity=identity)
        self._mark_changed(row)
        self._refresh_row(row)
        self._draw_timeline()
        self._fit_span_view(row)
        self._seek(row["closed"] if row["closed"] is not None else 0.0)
        self._update_thumbs(force=True)
        self._status(self.tr("updated_row", closed=self.tr("Start") if closed is None else fmt_time(closed), opened=self.tr("EOF") if opened is None else fmt_time(opened), identity=identity))

    # ------------------------------------------------------------- actions

    def _mark_changed(self, row):
        if row["status"] in ("added", "deleted"):
            # added rows keep their label; deleted rows stay deleted
            # (restore recomputes the status explicitly)
            self.dirty = True
            self._update_counts()
            return
        changed = (row["closed"], row["opened"], row["identity"]) != row["orig"]
        row["status"] = "edited" if changed else "orig"
        self.dirty = True
        self._update_counts()

    def _add_row(self, closed=None, opened=None):
        if self.current_file is None or self.cap is None:
            messagebox.showinfo(self.tr("Add row"), self.tr("Select a row / load a video first."))
            return
        if closed is None:
            closed = int(self.playhead)
        closed = max(0, min(closed, int(self.dur) - 1))
        if opened is None:
            opened = max(closed + 1, min(closed + 30, int(self.dur)))
        identity = suggest_identity(self.rows, self.current_file)
        r = dict(file=self.current_file, closed=closed, opened=opened,
                 identity=identity, status="added", pre_status=None,
                 orig=(closed, opened, identity))
        self.rows.append(r)
        self.rows.sort(key=row_sort_key)
        self._rebuild_rows()
        self._select_row(r)
        self._sync_props(r)
        self._fit_span_view(r)
        self._draw_timeline()
        self._update_thumbs(force=True)
        self.dirty = True
        self._update_counts()
        self._status(self.tr("added_row", identity=identity, closed=closed, opened=opened))
        return r

    def _delete_row(self, event=None):
        row = self._selected_row()
        if row is None:
            return
        if row["status"] == "deleted":
            return
        row["pre_status"] = row["status"]
        row["status"] = "deleted"
        self._mark_changed(row)
        self._refresh_row(row)
        self._update_counts()
        self._status(self.tr("row marked deleted (Restore or press R to undo)"))

    def _restore_row(self, event=None):
        row = self._selected_row()
        if row is None or row["status"] != "deleted":
            return
        changed = (row["closed"], row["opened"], row["identity"]) != row["orig"]
        row["status"] = row["pre_status"] if row["pre_status"] == "added" else (
            "edited" if changed else "orig")
        row["pre_status"] = None
        self._mark_changed(row)
        self._refresh_row(row)
        self._update_counts()
        self._status(self.tr("row restored"))

    def _set_closed_here(self):
        row = self._selected_row()
        if row is None or self.cap is None:
            self._status(self.tr("select a row with the video loaded first"))
            return
        self._set_boundary("closed", self.playhead)
        self._update_thumbs(which="closed")
        self._status(self.tr("boundary_set", which=self.tr("closed"), value=self.tr("Start") if row["closed"] is None else fmt_time(row["closed"]), playhead=fmt_time(int(self.playhead))))

    def _set_opened_here(self):
        row = self._selected_row()
        if row is None or self.cap is None:
            self._status(self.tr("select a row with the video loaded first"))
            return
        self._set_boundary("opened", self.playhead)
        self._update_thumbs(which="opened")
        self._status(self.tr("boundary_set", which=self.tr("opened"), value=self.tr("EOF") if row["opened"] is None else fmt_time(row["opened"]), playhead=fmt_time(int(self.playhead))))

    def _reset_row(self, event=None):
        """Revert the selected row's closed/opened/identity to the values it
        was loaded with (or added with)."""
        row = self._selected_row()
        if row is None:
            return
        if row["status"] == "deleted":
            self._status(self.tr("row is deleted - Restore it first (R), then Reset"))
            return
        oc, oo, oid = row["orig"]
        if (row["closed"], row["opened"], row["identity"]) == (oc, oo, oid):
            self._status(self.tr("row already matches its original values"))
            return
        row.update(closed=oc, opened=oo, identity=oid)
        self._mark_changed(row)
        self._sync_props(row)
        self._refresh_row(row)
        self._draw_timeline()
        self._fit_span_view(row)
        self._seek(row["closed"] if row["closed"] is not None else 0.0)
        self._update_thumbs(force=True)
        self._status(self.tr("reset_row", closed=self.tr("Start") if oc is None else fmt_time(oc), opened=self.tr("EOF") if oo is None else fmt_time(oo), identity=oid))

    def _nudge_closed(self, event):
        self._nudge_closed_by(-10 if (event.state & 0x1) else -1)

    def _nudge_closed_by(self, d: int):
        row = self._selected_row()
        if row is None or self.cap is None:
            return
        limit = (row["opened"] if row["opened"] is not None else self.dur) - 1
        row["closed"] = max(0, min((row["closed"] or 0) + d, int(limit)))
        self._after_boundary_edit(row, "closed")

    def _nudge_opened(self, event):
        self._nudge_opened_by(10 if (event.state & 0x1) else 1)

    def _nudge_opened_by(self, d: int):
        row = self._selected_row()
        if row is None or self.cap is None:
            return
        if row["opened"] is None:
            row["opened"] = int(self.dur) - 1
        row["opened"] = max(row["closed"] + 1 if row["closed"] is not None else 1,
                            min(row["opened"] + d, int(self.dur)))
        self._after_boundary_edit(row, "opened")

    def _after_boundary_edit(self, row, which):
        self._mark_changed(row)
        self._sync_props(row)
        self._refresh_row(row)
        self._draw_timeline()
        self._update_thumbs(which=which)
        if which == "closed":
            self._seek(row["closed"])

    # ----------------------------------------------------------------- save

    def open_csv(self, event=None):
        path = filedialog.askopenfilename(
            title=self.tr("Open session list"), filetypes=[("CSV", "*.csv"), (self.tr("All"), "*.*")],
            initialdir=os.path.dirname(self.csv_path) or ".",
            initialfile=os.path.basename(self.csv_path))
        if not path:
            return
        if self.dirty and not messagebox.askyesno(
                self.tr("Unsaved changes"), self.tr("Discard unsaved changes and open the new list?")):
            return
        try:
            rows = load_csv(path)
        except (OSError, ValueError, KeyError, csv.Error) as e:
            messagebox.showerror(self.tr("CSV error"), str(e))
            return
        self._stop_play()
        self._release_cap_thumb()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.current_file = None
        self.current_path = None
        self.dur = 0.0
        self.view0, self.view1 = 0.0, 1.0
        self.tree.selection_remove(*self.tree.selection())
        self.playhead = 0.0
        self._view_anchor_cache = (None, 0.0)
        for entry in (self.ent_closed, self.ent_opened, self.cmb_identity):
            entry.delete(0, "end")
        self.cmb_identity["values"] = ()
        self.vcan.delete("all")
        self.vcan.create_text(VIDEO_W // 2, VIDEO_H // 2,
                              text=self.tr("Select a row to load the video"), fill="#888",
                              font=(self.font_family, 12), tags="placeholder")
        self._update_thumbs()
        self.csv_path = os.path.abspath(path)
        self.lbl_csv.config(text=os.path.basename(self.csv_path))
        self.rows = rows
        if not self.explicit_root:
            self.dataset_root = os.path.dirname(self.csv_path)
        self.dirty = False
        self._rebuild_rows()
        self._draw_timeline()
        self._update_playhead_ui()
        self._status(self.tr("opened {path}: {count} rows", path=self.csv_path, count=len(self.rows)))

    def save_csv(self, ask_path: bool = False, silent: bool = False, event=None):
        path = self.csv_path
        if ask_path:
            path = filedialog.asksaveasfilename(
                title=self.tr("Save session list as"), defaultextension=".csv",
                initialfile=os.path.basename(self.csv_path))
            if not path:
                return
        try:
            n = save_csv(path, self.rows)
        except (OSError, csv.Error) as e:
            messagebox.showerror(self.tr("CSV error"), str(e))
            return False
        self.csv_path = path
        self.lbl_csv.config(text=os.path.basename(self.csv_path))
        # the saved file is now the baseline: reset statuses
        for r in self.rows:
            if r["status"] != "deleted":
                r["orig"] = (r["closed"], r["opened"], r["identity"])
                r["status"] = "orig"
                r["pre_status"] = None
        self.rows = [r for r in self.rows if r["status"] != "deleted"]
        self.dirty = False
        self._rebuild_rows()
        self._status(self.tr("saved_rows", n=n, path=path))
        if not silent:
            messagebox.showinfo(self.tr("Saved"), self.tr("saved_dialog", n=n, path=path))
        return True

    # --------------------------------------------------------------- status

    def _status(self, text: str):
        self.lbl_status_l.config(text=text)
        if self._flash_job:
            self.root.after_cancel(self._flash_job)

    def _update_counts(self):
        tot = len(self.rows)
        vis = len(self.tree.get_children())
        n_ed = sum(1 for r in self.rows if r["status"] == "edited")
        n_ad = sum(1 for r in self.rows if r["status"] == "added")
        n_de = sum(1 for r in self.rows if r["status"] == "deleted")
        self.lbl_status_r.config(
            text=self.tr("counts", tot=tot, vis=vis, n_ed=n_ed, n_ad=n_ad, n_de=n_de))

    # ---------------------------------------------------------------- misc

    def show_help(self, event=None):
        win = tk.Toplevel(self.root)
        win.title(self.tr("How to use the session confirmer"))
        win.geometry("620x520")
        txt = tk.Text(win, wrap="word", font=(self.font_family, 10))
        sb = ttk.Scrollbar(win, orient="vertical", command=txt.yview)
        sb.pack(side="right", fill="y")
        txt.configure(yscrollcommand=sb.set)
        txt.pack(fill="both", expand=True, padx=8, pady=8)
        txt.insert("1.0", HELP_JA if self.lang == "ja" else """WORKFLOW
1. Click a row -> the video loads and jumps to the session start.
2. Press Space to play (loops over the span while "Loop span" is on).
3. Verify the door closes/opens exactly at the highlighted boundaries.
4. Adjust: drag the yellow handles on the timeline, press [ / ], or type
   in the properties panel (seconds or H:MM:SS) and press Apply/Enter.
   Quick capture: step to the exact frame with Left/Right, then press
   "= Closed" / "= Opened" to set that boundary to the current frame.
   "Reset" reverts the row to the values it was loaded with.
   The "Boundary frames" panel shows the actual video frame at each
   boundary, with its own -1 s / +1 s buttons under each image.
5. Fix the identity in the properties panel (combo lists the identities
   already used in this video; you may type a new one).
6. Delete wrong rows (Delete key); Restore brings them back.
7. Save with Ctrl+S (or Save As… to keep the original untouched).

TIMELINE (trackbar)
* green span = the session (yellow = edited, blue = added)
* drag a yellow handle      -> move that boundary (to the very end = EOF)
* click / drag the track    -> scrub the video (seeks on release)
* right-drag on the track   -> create a NEW session over the dragged region
* mouse wheel               -> zoom in/out around the cursor
* middle-drag               -> pan the zoomed view
* "Fit video" button        -> zoom back out to the whole recording

KEYBOARD
  Space        play / pause
  Left/Right   step 1 frame   (Shift: 1 second)
  Home/End     jump to closed / opened
  [ / ]        nudge closed -1 / opened +1 second   (Shift: 10 s)
  N            add a row at the playhead (30 s default span)
  Delete       mark row deleted      R: restore it
  Up/Down      previous / next row
  F            jump to filter box    (substring on file or identity)
  Ctrl+S       save       Ctrl+Shift+S: save as
  ?            this help

SEMANTICS
* closed/opened are stride-30 sample indexes (whole seconds at 30 fps).
* blank closed  = session starts at video start (rare).
* blank opened  = video ends while the person is still seated (EOF).
* identity labels are per video: <date>_<cam>_<stream>#N.
* rows are re-sorted by (file, closed, identity #) when saving.
""")
        txt.config(state="disabled")

    def _on_close(self):
        if self.dirty:
            answer = messagebox.askyesnocancel(
                self.tr("Unsaved changes"), self.tr("close_prompt"))
            if answer is None:
                return
            if answer and not self.save_csv(silent=True):
                return
        self._stop_play()
        self._release_cap_thumb()
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()

    # ------------------------------------------------------------ selftest

    def run_selftest(self):
        root = self.root
        ok = lambda name: print(f"  [ok] {name}")
        assert len(self.rows) >= 1000, f"expected a full list, got {len(self.rows)}"
        ok(f"loaded {len(self.rows)} rows from {self.csv_path}")

        r0 = self.rows[0]
        self._load_video(r0["file"])
        assert self.cap is not None and self.dur > 100, "video failed to load"
        ok(f"loaded video {r0['file']} ({int(self.dur)} s, kind={self.current_kind})")

        self._seek(r0["closed"] if r0["closed"] is not None else 0)
        assert 0 <= self.playhead <= self.dur
        ok(f"seek to closed={r0['closed']} -> playhead {self.playhead:.2f} s")

        # short playback check
        t0 = self.playhead
        self._toggle_play()
        for _ in range(60):
            self.root.update()
            time.sleep(0.02)
        self._stop_play()
        assert self.playhead > t0 + 0.3, f"playback did not advance ({t0} -> {self.playhead})"
        ok(f"playback advanced {t0:.1f} s -> {self.playhead:.1f} s")

        # nudge boundary
        c0 = r0["closed"]
        r0["closed"] = c0 + 1
        self._mark_changed(r0)
        assert r0["status"] == "edited"
        ok("nudge -> row marked edited")

        # set boundaries to the current playhead frame
        self._select_row(r0)
        self._seek(100.0)
        self._set_closed_here()
        assert r0["closed"] == 100, r0["closed"]
        self._seek(200.0)
        self._set_opened_here()
        assert r0["opened"] == 200, r0["opened"]
        assert r0["status"] == "edited"
        ok("set closed/opened to playhead frame (100 / 200)")

        # reset the row back to its original values
        self._reset_row()
        assert (r0["closed"], r0["opened"], r0["identity"]) == r0["orig"], \
            (r0["closed"], r0["opened"], r0["identity"], r0["orig"])
        assert r0["status"] == "orig", r0["status"]
        ok("reset row to original values")

        # boundary thumbnails + dedicated +/-1 s buttons
        self._update_thumbs(force=True)
        assert self.cap_thumb is not None, "thumbnail capture not opened"
        assert self._thumb_imgs.get("closed") is not None, "closed thumb missing"
        assert self._thumb_imgs.get("opened") is not None, "opened thumb missing"
        ok("boundary thumbnails rendered")
        self._thumb_nudge("closed", 1)
        assert r0["closed"] == r0["orig"][0] + 1, r0["closed"]
        self._thumb_nudge("opened", -1)
        assert r0["opened"] == r0["orig"][1] - 1, r0["opened"]
        self._thumb_nudge("closed", -1)
        self._thumb_nudge("opened", 1)
        assert (r0["closed"], r0["opened"]) == (r0["orig"][0], r0["orig"][1])
        ok("thumb +/-1 s buttons nudge closed/opened in both directions")
        self._reset_row()
        assert (r0["closed"], r0["opened"], r0["identity"]) == r0["orig"]
        ok("reset after thumb nudges")

        # add + delete + restore
        n0 = len(self.rows)
        last = self._add_row(closed=max(1, int(self.playhead)),
                             opened=max(2, int(self.playhead) + 30))
        assert len(self.rows) == n0 + 1
        ok("add row")
        self._select_row(last)
        self._delete_row()
        assert last["status"] == "deleted"
        ok("delete row")
        self._restore_row()
        assert last["status"] == "added"
        ok("restore row")

        # filter toggles must preserve the scroll position (no jump to top)
        root.update()
        self.tree.yview_moveto(0)
        self.tree.yview_scroll(5, "units")   # 5 rows down, still within the
        root.update()                        # current video's rows
        kids = self.tree.get_children()
        top_before = next(k for k in kids if self.tree.bbox(k))
        y_before = self.tree.bbox(top_before)[1]
        assert self.rows_by_id[top_before]["file"] == self.current_file, \
            "test anchor row is not from the current video"
        row_h = self._row_height()
        view_cap = max(1, self.tree.winfo_height() // row_h)

        def top_visible():
            return next(k for k in self.tree.get_children() if self.tree.bbox(k))

        self.only_cur.set(True)
        root.update()
        n_vis = len(self.tree.get_children())
        top_after = top_visible()
        if n_vis <= view_cap:
            # whole filtered list fits the window: nothing can be scrolled
            assert top_after == self.tree.get_children()[0]
        else:
            assert top_after == top_before, (top_after, top_before)
            assert abs(self.tree.bbox(top_after)[1] - y_before) <= 2
        self.only_cur.set(False)
        root.update()
        top_after = top_visible()
        assert top_after == top_before, (top_after, top_before)
        assert abs(self.tree.bbox(top_after)[1] - y_before) <= 2, \
            (self.tree.bbox(top_after), y_before)
        ok(f"filter toggle preserves scroll position (row {kids.index(top_before)})")

        # save to temp and verify round trip (nothing deleted -> all rows kept)
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            tmp = f.name
        n = save_csv(tmp, self.rows)
        back = load_csv(tmp)
        assert len(back) == n == len(self.rows), (len(back), n, len(self.rows))
        os.unlink(tmp)
        ok(f"save/load round trip ({n} rows)")

        # recovered-video resolution
        rec = next((r for r in self.rows
                    if file_to_key(r["file"]) in ("2026-06-16_left_001",
                                                   "2026-06-29_right_000")), None)
        if rec is not None:
            p, kind = resolve_video(rec["file"], self.dataset_root)
            assert p is not None and kind == "recovered", "recovered fallback failed"
            ok(f"recovered fallback: {rec['file']} -> {os.path.basename(p)}")
        else:
            ok("recovered fallback: no such row (skipped)")

        print("SELFTEST PASS")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--csv", help="path to the session CSV")
    ap.add_argument("--dataset-root", help="base directory for relative video paths")
    ap.add_argument("--lang", choices=("en", "ja"), default="en")
    ap.add_argument("--selftest", action="store_true", help="run dataset-specific smoke test")
    ap.add_argument("--font-family", help="override UI font with an installed Japanese-capable family")
    ap.add_argument("--font-check", action="store_true", help="show the selected UI font and a Japanese test string without opening a CSV")
    args = ap.parse_args()
    if args.font_family:
        os.environ["CONFIRM_FONT_FAMILY"] = args.font_family
    root = tk.Tk()
    root.withdraw()
    family = configure_fonts(root)
    if args.font_check:
        print(f"Selected UI font: {family!r}".encode("ascii", "backslashreplace").decode("ascii"))
        print(f"Tk version: {root.tk.call('info', 'patchlevel')}")
        root.title("Japanese font check")
        ttk.Label(root, text=f"Font: {family}\n日本語・漢字・ひらがな・カタカナ\n閉扉 / 開扉 / 保存 / 確認", padding=20).pack()
        ttk.Button(root, text="Close / 閉じる", command=root.destroy).pack(pady=10)
        root.deiconify()
        root.mainloop()
        return
    path = args.csv or next((str(p) for p in (Path.cwd() / "avatar_sessions.csv",
               Path(SCRIPT_DIR) / "avatar_sessions.csv", Path(DEFAULT_CSV)) if p.is_file()), None)
    if not path and not args.selftest:
        path = filedialog.askopenfilename(parent=root,
            title=translate(args.lang, "Open session list"), filetypes=[("CSV", "*.csv"), ("*", "*.*")])
    if not path:
        root.destroy()
        return
    width = min(1500, max(800, root.winfo_screenwidth() - 60))
    height = min(960, max(500, root.winfo_screenheight() - 100))
    root.geometry(f"{width}x{height}")
    try:
        app = ConfirmApp(root, path, selftest=args.selftest, lang=args.lang,
                         dataset_root=args.dataset_root)
    except (OSError, ValueError, KeyError, csv.Error) as e:
        messagebox.showerror(translate(args.lang, "CSV error"), str(e), parent=root)
        root.destroy()
        sys.exit(1)
    root.deiconify()

    if args.selftest:
        try:
            app.run_selftest()
        finally:
            root.destroy()
        return

    app.root.mainloop()


if __name__ == "__main__":
    main()
