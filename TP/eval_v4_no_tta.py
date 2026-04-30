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
ns = np.load('results_v4_clean/norm_stats.npy')
mean, std = ns[0], ns[1]
test_ds = DS(meta['test'], mean, std)
loader = DataLoader(test_ds, batch_size=64, num_workers=0)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = TFCGCN(num_classes=18).to(device)
ckpt = torch.load('results_v4_clean/best_model.pth', map_location=device, weights_only=True)
model.load_state_dict(ckpt['model_state'])
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for xJ,xB,xC,y in loader:
        p = model(xJ.to(device), xB.to(device), xC.to(device)).argmax(1).cpu()
        all_preds.extend(p.numpy()); all_labels.extend(y.numpy())

from sklearn.metrics import accuracy_score, f1_score, classification_report
acc = accuracy_score(all_labels, all_preds)
f1  = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
print(f"No-TTA -> Accuracy: {acc:.4f}  F1: {f1:.4f}")
print(classification_report(all_labels, all_preds, target_names=meta['classes'], zero_division=0))
