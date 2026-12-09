"""Tile the saved jpgs into one image. usage: python3 contact_sheet.py OUT.jpg COLS PATTERN [PATTERN ...]
one row per PATTERN (e.g. '/tmp/dual/run_a_*.jpg'), COLS frames evenly picked from each."""
import sys, glob, cv2, numpy as np
out, cols, pats = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
rows = []
for p in pats:
    fs = sorted(glob.glob(p)); pick = [fs[int(j * (len(fs) - 1) / max(1, cols - 1))] for j in range(cols)] if fs else []
    ims = [cv2.resize(cv2.imread(f), (320, 240)) for f in pick] + [np.zeros((240, 320, 3), np.uint8)] * (cols - len(pick))
    rows.append(np.hstack(ims))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
