"""lists every npz that does not load completely (crash of 2026-12-30 18:03)"""
import glob, zipfile, sys
for f in sorted(glob.glob("*_npz/*.npz")):
    try: r = zipfile.ZipFile(f).testzip(); ok = r is None
    except Exception as e: ok = False
    if not ok: print("DAMAGED", f)
print("checked", len(glob.glob("*_npz/*.npz")))
