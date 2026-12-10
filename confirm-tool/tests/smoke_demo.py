"""Synthetic integration test and optional screenshot capture. No real participant data."""
import csv, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tkinter as tk
from tkinter import font
import cv2
import numpy as np
from PIL import ImageGrab
from confirm_tool import ConfirmApp, load_csv, save_csv, resolve_video


def make_demo(base):
    rel = 'avatar/2026-06-15/left/stream-000.mp4'
    path = base / rel
    path.parent.mkdir(parents=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (640, 360))
    assert w.isOpened()
    for i in range(30*42):
        t = i/30
        closed = 5 <= t < 24 or 29 <= t < 38
        im = np.full((360,640,3), (207,211,214), np.uint8)
        cv2.rectangle(im,(0,267),(640,360),(158,163,165),-1)
        cv2.rectangle(im,(44,36),(220,294),(104,112,120),-1)
        cv2.rectangle(im,(52,44),(212,286),(184,187,182) if closed else (65,69,72),-1)
        if closed:
            cv2.rectangle(im,(184,154),(193,177),(75,80,85),-1)
        else:
            cv2.rectangle(im,(55,46),(102,284),(177,181,176),-1)
        cv2.rectangle(im,(318,72),(550,252),(240,241,238),-1)
        cv2.rectangle(im,(326,80),(542,244),(163,172,172),2)
        cv2.rectangle(im,(310,239),(559,261),(101,105,111),-1)
        cv2.rectangle(im,(327,261),(342,326),(94,97,100),-1)
        cv2.rectangle(im,(529,261),(544,326),(94,97,100),-1)
        if closed:
            cv2.circle(im,(435,153),24,(118,133,154),-1)
            cv2.ellipse(im,(435,211),(45,45),0,180,360,(91,116,137),-1)
            cv2.rectangle(im,(410,212),(460,240),(91,116,137),-1)
        cv2.rectangle(im,(0,0),(640,26),(39,44,50),-1)
        cv2.putText(im, f'SYNTHETIC DEMO  |  {t:05.2f} s', (12,18),cv2.FONT_HERSHEY_SIMPLEX,.49,(240,240,240),1,cv2.LINE_AA)
        w.write(im)
    w.release()
    p = base/'avatar_sessions.csv'
    with p.open('w',newline='',encoding='utf-8') as f:
        out = csv.writer(f); out.writerow(['file','closed','opened','identity']); out.writerows([(rel,5,24,'2026-06-15_left_000#1'),(rel,29,38,'2026-06-15_left_000#2'),(rel,39,'','2026-06-15_left_000#3')])
    return p


def capture(root, name, out):
    root.update(); time.sleep(.15); root.update()
    if out:
        x,y = root.winfo_rootx(),root.winfo_rooty()
        ImageGrab.grab(bbox=(x,max(0,y-28),x+root.winfo_width(),y+root.winfo_height())).save(out/name)


def run(out=None):
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp); p=make_demo(base)
        assert resolve_video(load_csv(p)[0]['file'],base)[1]=='original'
        root=tk.Tk(); root.geometry('1500x1010+10+35')
        a=ConfirmApp(root,str(p)); root.update()
        assert font.nametofont("TkDefaultFont", root=root).cget("family") == a.font_family
        assert font.nametofont("TkMenuFont", root=root).cget("family") == a.font_family
        print(f"UI font selected by production code: {a.font_family}")
        a._select_row(a.rows[0]); root.update()
        assert a.cap is not None and abs(a.playhead-5)<1e-6
        assert a._thumb_imgs.get('closed') and a._thumb_imgs.get('opened')
        a._seek(5+1/a.fps); assert round(a.playhead*a.fps)==151
        a._seek(a.playhead-1/a.fps); assert round(a.playhead*a.fps)==150
        capture(root,'overview-en.png',out)
        a._thumb_nudge('closed',1); assert a.rows[0]['closed']==6 and a.dirty
        a.set_language('ja'); root.update(); assert a.tree.heading('closed')['text']=='閉扉'
        assert a.rows[0]['closed']==6 and a.dirty and a._selected_row() is a.rows[0]
        capture(root,'edit-ja.png',out)
        a.set_language('en'); capture(root,'edit-en.png',out)
        a._reset_row(); assert a.rows[0]['closed']==5
        a.set_language('ja'); capture(root,'overview-ja.png',out)
        a._add_row(10,14); root.update(); assert len(a.rows)==4
        new=a._selected_row(); assert new['status']=='added'
        a._delete_row(); assert new['status']=='deleted'
        a._restore_row(); assert new['status']=='added'
        a._delete_row(); assert a.save_csv(silent=True); assert len(load_csv(p))==3 and len(a.rows)==3
        a._select_row(a.rows[0]); root.update(); a._seek(8); a._toggle_play();
        end=time.monotonic()+.4
        while time.monotonic()<end: root.update(); time.sleep(.01)
        a._stop_play(); assert a.playhead>8
        a._thumb_nudge('closed',1)
        with patch('confirm_tool.messagebox.askyesnocancel',return_value=None): a._on_close()
        assert a.dirty
        with patch('confirm_tool.messagebox.askyesnocancel',return_value=False): a._on_close()
        assert load_csv(p)[0]['closed']==5
        print('PASS: synthetic video, frame stepping, thumbnails, language switching, add/delete/restore, save, playback, cancel/discard close')
        # Japanese startup and switching back.
        root=tk.Tk(); root.geometry('1500x1010+10+35'); a=ConfirmApp(root,str(p),lang='ja'); root.update()
        a.set_language('en'); assert a.tree.heading('closed')['text']=='closed'; root.destroy()
        print('PASS: Japanese startup and English switch')

if __name__=='__main__':
    out=Path(sys.argv[1]) if len(sys.argv)>1 else None
    if out: out.mkdir(parents=True,exist_ok=True)
    run(out)
