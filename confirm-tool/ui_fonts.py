"""Choose installed Japanese-capable UI fonts; no font downloads or bundles."""
import os
import sys
import tkinter.font as tkfont
from tkinter import ttk

WINDOWS = ("Meiryo", "Yu Gothic UI", "Yu Gothic", "MS UI Gothic", "MS Gothic", "MS PGothic", "MS Mincho")
LINUX = ("Noto Sans CJK JP", "Noto Sans JP", "IPA Gothic", "IPAGothic", "IPA PGothic", "IPAPGothic", "TakaoGothic", "VL Gothic")
MAC = ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Osaka")
JAPANESE_ALIASES = ("メイリオ", "游ゴシック", "ＭＳ ゴシック", "ＭＳ Ｐゴシック", "ＭＳ 明朝", "ヒラギノ角ゴシック")


def select_family(families, platform=None, override=None):
    """Return the exact installed family name, or None; never silently invent a font."""
    available = {name.casefold(): name for name in families}
    if override:
        if override.casefold() in available:
            return available[override.casefold()]
        raise ValueError(f"Requested font not installed: {override!r}")
    platform = platform or sys.platform
    preferred = WINDOWS if platform.startswith('win') else MAC if platform == 'darwin' else LINUX
    for name in (*preferred, *WINDOWS, *LINUX, *MAC, *JAPANESE_ALIASES):
        if name.casefold() in available:
            return available[name.casefold()]
    return None


def configure_fonts(root):
    """Apply once per root, before any app widgets exist; support both languages."""
    existing = getattr(root, '_confirm_fonts', None)
    if existing is not None:
        return existing
    available = tkfont.families(root)
    override = os.environ.get('CONFIRM_FONT_FAMILY')
    try:
        family = select_family(available, override=override)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        family = select_family(available)
    if family is None:
        print('WARNING: No recognized Japanese UI font found. Install a Japanese font (Meiryo or Noto Sans CJK JP) or set CONFIRM_FONT_FAMILY.', file=sys.stderr)
        family = tkfont.nametofont('TkDefaultFont', root=root).actual('family')
    for name in tkfont.names(root):
        if name.startswith('Tk'):
            tkfont.nametofont(name, root=root).configure(family=family)
    root.option_add('*Font', 'TkDefaultFont')
    root.option_add('*Menu.font', 'TkMenuFont')
    style = ttk.Style(root)
    for name in ('.', 'TButton', 'TCheckbutton', 'TRadiobutton', 'TLabel', 'TEntry', 'TCombobox', 'TLabelframe.Label', 'Treeview'):
        style.configure(name, font='TkDefaultFont')
    style.configure('Treeview.Heading', font='TkHeadingFont')
    default = tkfont.nametofont('TkDefaultFont', root=root)
    style.configure('Treeview', rowheight=max(default.metrics('linespace') + 6, int(root.tk.call('tk', 'scaling') * 14)))
    root._confirm_fonts = family
    return family
