# Avatar session confirmation tool / アバターセッション確認ツール

Tkinter GUI for reviewing the four-column `avatar_sessions.csv` produced by the face-based pipeline. Review door-close / door-open boundaries and per-video identities, then save the corrected list.

## Quick start / 起動方法

**Windows:** extract the ZIP, install Python 3.10+ with Tcl/Tk (3.12 recommended), double-click `setup.bat` once, then `run.bat`. If a CSV is not found automatically, select it in the file chooser. An existing Conda environment with the dependencies also works; a local `.venv` takes priority.

**Windows:** ZIPを展開し、Tcl/Tk付きのPython 3.10以上（3.12推奨）をインストールします。初回は `setup.bat`、以降は `run.bat` をダブルクリックしてください。

**Linux:** `./run.sh` uses a local `.venv`, an active Conda environment, the original GVS interpreter if present, or `python3`. Set `CONFIRM_PYTHON` to override it. Install dependencies with `python -m pip install -r requirements.txt` in your environment (Tk is provided by Python/OS, not pip).

```bat
run.bat --lang ja --csv "D:\Dataset\avatar_sessions.csv"
run.bat --csv "D:\Reviews\review.csv" --dataset-root "D:\Dataset"
```

```bash
./run.sh --lang en --csv /path/to/Dataset/avatar_sessions.csv
```

Language can be changed from the **Language / 言語** menu without restarting. The English CSV headers (`file,closed,opened,identity`) are unchanged. Relative video paths resolve from the CSV directory unless `--dataset-root` is specified. Recovered videos use `.ai/data/recovered/<key>.mp4` under that root.

## Illustrated offline manuals / マニュアル

Open [manual/index.html](manual/index.html), or choose **Help → User manual** in the app.

- [English manual](manual/en.html)
- [日本語マニュアル](manual/ja.html)

Screenshots were captured from the real updated GUI using a generated synthetic booth video. They contain no real participants. Use **Save As** to retain the original CSV. Times are stored as integer seconds; the exact frame can be inspected, but not stored as a fractional second.

## Developer notes

- `confirm_tool.py`: application, video playback, CSV I/O, and timeline.
- `i18n.py`: English/Japanese interface catalog and Japanese in-app help. CSV values and internal state keys are not translated.
- `run.bat` / `setup.bat`: Windows launch and optional local virtual environment setup.
- `run.sh`: portable Linux launcher with backward-compatible GVS fallback.
- `requirements.txt`: Python dependencies (Tk is a system/Python dependency).
- `tests/smoke_demo.py`: synthetic integration test, optional screenshot generator. Run on a desktop using `python tests/smoke_demo.py`; on Linux without a display, use `xvfb-run -a python tests/smoke_demo.py`. To regenerate screenshots on Linux: `xvfb-run -a -s '-screen 0 1600x1120x24' python tests/smoke_demo.py manual/images`.
- `--selftest`: original dataset-specific smoke test retained; requires the original full dataset and its known timings.

See [CHANGES.md](CHANGES.md) for review findings, validation and limitations.

## Japanese font troubleshooting / 日本語の文字表示

The application now automatically selects an installed Japanese-capable font (e.g. Meiryo on Windows, Noto Sans CJK JP on Linux). No font files are bundled. If Japanese appears as squares or garbled symbols, run the standalone font check before opening a CSV:

```bat
run.bat --font-check
run.bat --lang ja --font-family "Meiryo"
```

```bash
./run.sh --font-check
# Ubuntu/Debian, if no suitable Japanese font is installed:
sudo apt install fonts-noto-cjk
./run.sh --lang ja --font-family "Noto Sans CJK JP"
```

On Windows, install Japanese Supplemental Fonts via Settings (Optional features) if no Japanese font is available. The selected font applies to Tk/ttk application controls, menus, help and canvas text. Native Windows dialogs and window decorations may use OS-managed fonts instead. Restart after installing a font. An unavailable explicit font name produces a console warning and falls back to automatic selection.

日本語が四角や記号で表示される場合は、上記の `--font-check` で確認してください。日本語対応フォントがない場合は、Windowsの「日本語の補助フォント」またはLinuxの Noto Sans CJK JP をインストールしてから、アプリを再起動してください。
