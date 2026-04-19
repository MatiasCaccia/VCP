"""Estima tiempo de extracción sobre 10 videos."""
import time, json
from pathlib import Path
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location("_pose", Path(__file__).parent / "02_extract_pose.py")
_mod  = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mod)

detector = _mod.make_detector()

with open("processed_data/metadata.json") as f:
    meta = json.load(f)

samples = meta["train"][:10]
t0 = time.time()
ok = 0
for item in samples:
    r = _mod.process_video(item["path"], detector)
    if r is not None: ok += 1
elapsed = time.time() - t0
detector.close()

total = len(meta["train"]) + len(meta["val"]) + len(meta["test"])
est = elapsed / 10 * total
print(f"10 videos en {elapsed:.1f}s → {elapsed/10:.2f}s/video")
print(f"Estimado total ({total} videos): {est/60:.1f} min")
print(f"Detecciones exitosas: {ok}/10")
