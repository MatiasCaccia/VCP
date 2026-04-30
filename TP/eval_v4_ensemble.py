"""
Ensemble de modelos TFC-GCN v4 con diferentes semillas.
Promedia las probabilidades softmax sobre los checkpoints disponibles.
"""
import json, torch, numpy as np, sys
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util
_spec = importlib.util.spec_from_file_location("_model", Path(__file__).parent / "03_tfc_gcn_model.py")
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
TFCGCN = _mod.TFCGCN

class DS(Dataset):
    def __init__(self, items, mean, std):
        self.items = [it for it in items if it.get('feature_path')]
        self.m = mean[:, None, None]; self.s = std[:, None, None]
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        feat = (np.load(self.items[idx]['feature_path']).astype(np.float32) - self.m) / self.s
        feat = torch.from_numpy(feat)
        return feat[0:3], feat[3:6], feat[6:9], torch.tensor(self.items[idx]['label'], dtype=torch.long)

with open('processed_data/metadata_clean.json') as f: meta = json.load(f)

# Checkpoints de cada seed
RUNS = [
    ('results_v4_clean',  'seed=42'),
    ('results_v4_s0',     'seed=0'),
    ('results_v4_s1',     'seed=1'),
]

device = 'cuda' if torch.cuda.is_available() else 'cpu'
test_items = [it for it in meta['test'] if it.get('feature_path')]

print(f"Ensemble de {len(RUNS)} modelos sobre {len(test_items)} muestras de test\n")

ensemble_probs = None
all_labels = None

for run_dir, label in RUNS:
    run_path = Path(run_dir)
    if not (run_path / 'best_model.pth').exists():
        print(f"  SKIP: {run_dir} (no checkpoint)")
        continue

    ns = np.load(run_path / 'norm_stats.npy')
    mean, std = ns[0], ns[1]
    ds = DS(test_items, mean, std)
    loader = DataLoader(ds, batch_size=64, num_workers=0)

    model = TFCGCN(num_classes=18).to(device)
    ckpt = torch.load(run_path / 'best_model.pth', map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    probs, labels = [], []
    with torch.no_grad():
        for xJ,xB,xC,y in loader:
            logits = model(xJ.to(device), xB.to(device), xC.to(device))
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.extend(y.numpy())
    probs = np.concatenate(probs, axis=0)
    preds = probs.argmax(axis=1)
    from sklearn.metrics import accuracy_score, f1_score
    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average='weighted', zero_division=0)
    print(f"  {label}: acc={acc:.4f}  F1={f1:.4f}  (val: {ckpt.get('val_acc',0):.4f})")

    if ensemble_probs is None:
        ensemble_probs = probs
        all_labels = labels
    else:
        ensemble_probs += probs

n_models = sum(1 for r, _ in RUNS if (Path(r) / 'best_model.pth').exists())
ensemble_probs /= n_models
ens_preds = ensemble_probs.argmax(axis=1)

from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, classification_report)
acc  = accuracy_score(all_labels, ens_preds)
prec = precision_score(all_labels, ens_preds, average='weighted', zero_division=0)
rec  = recall_score(all_labels,   ens_preds, average='weighted', zero_division=0)
f1   = f1_score(all_labels,       ens_preds, average='weighted', zero_division=0)

print(f"\n{'='*60}")
print(f"ENSEMBLE ({n_models} modelos)")
print(f"  Accuracy:  {acc:.4f}")
print(f"  Precision: {prec:.4f}")
print(f"  Recall:    {rec:.4f}")
print(f"  F1:        {f1:.4f}")
print(f"{'='*60}")
print(classification_report(all_labels, ens_preds, target_names=meta['classes'], zero_division=0))
