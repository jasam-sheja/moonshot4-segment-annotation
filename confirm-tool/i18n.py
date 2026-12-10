# -*- coding: utf-8 -*-
"""Interface strings. CSV fields and identity values are intentionally invariant."""
JA = {
    "Avatar session confirmer": "アバターセッション確認ツール",
    "Open CSV…": "CSVを開く…", "Save": "保存", "Save As…": "名前を付けて保存…", "Quit": "終了", "File": "ファイル", "Help": "ヘルプ", "Keyboard shortcuts": "操作方法・ショートカット", "User manual": "ユーザーマニュアル", "Language": "言語 / Language",
    "current video only": "現在の動画のみ", "changes only": "変更行のみ", "Filter:": "絞り込み:",
    "file": "動画ファイル", "closed": "閉扉", "opened": "開扉", "dur": "長さ（秒）", "identity": "識別ID", "state": "状態", "edited": "変更済", "added": "追加", "deleted": "削除", "Start": "先頭", "EOF": "動画末尾",
    "< Prev": "< 前へ", "Next >": "次へ >", "+ Add @ playhead": "+ 現在位置に追加", "Delete row": "行を削除", "Restore": "復元", "Save (Ctrl+S)": "保存 (Ctrl+S)",
    "Select a row to load the video": "行を選択して動画を読み込んでください", "<= Closed": "← 閉扉へ", "= Closed": "閉扉に設定", "Play": "再生", "Pause": "一時停止", "Loop span": "区間ループ", "Opened >=": "開扉へ →", "= Opened": "開扉に設定", "Reset": "元に戻す", "-1 s": "-1 秒", "+1 s": "+1 秒", "-1 f": "-1 コマ", "+1 f": "+1 コマ", "Fit video": "全体表示",
    "  Boundary frames ": " 境界フレーム ", "  Session properties ": " セッション情報 ", "Closed:": "閉扉:", "Opened:": "開扉:", "Apply": "適用", "Identity:": "識別ID:", "closed/opened: seconds or H:MM:SS; blank opened = EOF": "閉扉・開扉: 秒または H:MM:SS、開扉が空欄 = 動画末尾",
    "Video not found": "動画が見つかりません", "Video error": "動画エラー", " (recovered copy)": "（復旧版）", " (EOF)": "（動画末尾）", " (start)": "（先頭）", "n/a": "取得不可", "Invalid time": "時刻が無効です", "Use whole seconds or H:MM:SS.": "整数秒または H:MM:SS を入力してください。", "Missing identity": "識別ID未入力", "Identity must not be empty.": "識別IDを入力してください。", "Add row": "行を追加", "Select a row / load a video first.": "先に行を選択して動画を読み込んでください。", "row marked deleted (Restore or press R to undo)": "削除予定にしました（復元ボタンまたは R キーで取り消し）", "row restored": "行を復元しました", "select a row with the video loaded first": "先に動画を読み込んだ行を選択してください", "row is deleted - Restore it first (R), then Reset": "削除行です。先に復元（R）してから元に戻してください", "row already matches its original values": "既に元の値と一致しています", "Open session list": "セッション一覧を開く", "All": "すべて", "Unsaved changes": "未保存の変更", "Discard unsaved changes and open the new list?": "未保存の変更を破棄して新しい一覧を開きますか？", "Save session list as": "セッション一覧に名前を付けて保存", "Saved": "保存完了", "CSV error": "CSVエラー", "How to use the session confirmer": "セッション確認ツールの使い方", "Language changed": "表示言語を変更しました",
    "missing_video": "'{file}' を開けません。\n.ai/data/recovered/ に復旧版もありません。", "video_open_error": "動画を開けません: {path}", "metadata_error": "動画のメタデータが想定外です: {path}（フレーム数={n}, FPS={fps:.2f}）", "loaded_video": "読込: {file}{note} — {duration}, {fps:.1f} fps", "updated_row": "更新: 閉扉={closed} 開扉={opened} 識別ID={identity}", "added_row": "行を追加: {identity} [{closed}–{opened}]", "boundary_set": "{which} = {value}（再生位置 {playhead}）", "reset_row": "元に戻しました: 閉扉={closed} 開扉={opened} 識別ID={identity}", "opened {path}: {count} rows": "読込: {path}（{count} 行）", "saved_rows": "保存: {n} 行 → {path}", "saved_dialog": "{n} 行を保存しました:\n{path}", "counts": "全 {tot} 行（表示 {vis}） 変更 {n_ed}・追加 {n_ad}・削除 {n_de}", "close_prompt": "未保存の変更があります。\n\nはい = 保存して終了\nいいえ = 破棄して終了\nキャンセル = 作業を続ける",
}
EN = {
    "missing_video": "Cannot open '{file}'\nand no recovered copy exists in .ai/data/recovered/", "video_open_error": "cv2 failed to open {path}", "metadata_error": "Unexpected stream metadata for {path} (frames={n}, fps={fps:.2f})", "loaded_video": "loaded {file}{note} — {duration}, {fps:.1f} fps", "updated_row": "updated: closed={closed} opened={opened} identity={identity}", "added_row": "added row: {identity} [{closed}–{opened}]", "boundary_set": "{which} = {value} (playhead {playhead})", "reset_row": "reset to original: closed={closed} opened={opened} identity={identity}", "saved_rows": "SAVED {n} rows -> {path}", "saved_dialog": "{n} rows written to\n{path}", "counts": "rows: {tot} (shown {vis})   edited {n_ed} · added {n_ad} · deleted {n_de}", "close_prompt": "You have unsaved edits.\n\nYes = save & quit\nNo = discard & quit\nCancel = keep working",
}

def translate(lang, key, **kwargs):
    return (JA.get(key, EN.get(key, key)) if lang == "ja" else EN.get(key, key)).format(**kwargs)

HELP_JA = """操作手順
1. 左の一覧から行を選択すると、動画の閉扉時刻に移動します。
2. Space で再生・停止。「区間ループ」が有効なら区間を繰り返します。
3. 閉扉・開扉の境界を確認します。
4. 黄色のハンドルをドラッグするか、セッション情報に整数秒または H:MM:SS を入力して適用します。←/→ で1コマ移動し、閉扉・開扉に設定できます。境界フレームの ±1 秒ボタンは各境界を調整します。「元に戻す」で読み込み時（または追加時）の値に戻ります。
5. 識別IDは候補から選択するか、新しい値を入力して適用します。
6. 不要な行は削除し、必要なら保存前に復元します。
7. Ctrl+S で保存。元ファイルを残す場合は Ctrl+Shift+S。

タイムライン
緑=元の区間、黄=変更、青=追加、赤=削除予定。
左クリック/ドラッグ: 再生位置変更。黄色のハンドル: 境界変更。
右ドラッグ: 新規区間（2秒以上）。ホイール: 拡大・縮小。
中ボタンドラッグ: 横移動。「全体表示」: 動画全体。

ショートカット
Space: 再生/一時停止
←/→: 1コマ移動（Shift: 1秒）
Home/End: 閉扉/開扉へ移動
[ / ]: 閉扉 -1秒 / 開扉 +1秒（Shift: 10秒）
N: 現在位置に行を追加（既定30秒）
Delete: 削除、R: 復元、↑/↓: 前/次の行
F: 絞り込み、Ctrl+O: CSVを開く
Ctrl+S: 保存、Ctrl+Shift+S: 名前を付けて保存、?: ヘルプ

データの意味
CSVの閉扉・開扉は整数秒（30 fps、30フレーム間隔の検出結果）。閉扉の空欄は動画先頭、開扉の空欄は動画末尾。識別IDは動画ごとに管理します。保存すると削除行が除外され、ファイル・閉扉・ID番号順に整列します。詳細はヘルプのユーザーマニュアルをご覧ください。"""
