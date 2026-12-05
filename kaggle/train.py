import os, csv, json, time, random
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T
from PIL import Image

t0 = time.time()
STUDENT_ID = "FA23-BCS-117"
OUT = Path("/kaggle/working")
dev = "cuda"
print("GPUs:", torch.cuda.device_count())

files = []
for root, dirs, names in os.walk("/kaggle/input"):
    dirs[:] = [d for d in dirs if d not in ("images", "__MACOSX")]
    files += [Path(root) / n for n in names]

food = next(f.parent.parent for f in files if f.name == "classes.txt" and f.parent.name == "meta")
split_dir = next(f.parent for f in files if f.name == "test.txt" and f.parent.name != "meta")
batch = next((f for f in files if f.name.startswith("batch_") and f.suffix == ".csv"), None)
ckpt = next((f for f in files if f.name == "model.pt"), None)
print("food-101:", food, "| split:", split_dir, "| batch:", batch, "| checkpoint:", ckpt)

classes = [l.strip() for l in open(food / "meta" / "classes.txt") if l.strip()]
idx = {c: i for i, c in enumerate(classes)}
read = lambda p: [l.strip() for l in open(p) if l.strip()]
train_ids, test_ids = read(split_dir / "train.txt"), read(split_dir / "test.txt")
assert len(train_ids) == 70700 and len(test_ids) == 20200
assert not set(train_ids) & set(test_ids)
train = [(i, idx[i.split("/")[0]]) for i in train_ids]
test = [(i, idx[i.split("/")[0]]) for i in test_ids]


class Food(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, y = self.items[i]
        img = Image.open(food / "images" / f"{name}.jpg")
        img.draft("RGB", (256, 256))  # faster jpeg decode, CPU is the bottleneck on Kaggle
        return self.tf(img.convert("RGB")), y


norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), norm])
test_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])


def loader(items, tf, shuffle):
    return DataLoader(Food(items, tf), batch_size=128, shuffle=shuffle, drop_last=shuffle,
                      num_workers=os.cpu_count(), pin_memory=True, persistent_workers=True)


model = models.resnet50(weights=None if ckpt else models.ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(model.fc.in_features, len(classes))
if ckpt:
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
model = model.to(dev, memory_format=torch.channels_last)
multi = nn.DataParallel(model)

if ckpt:
    assert batch, "checkpoint found but no batch_*.csv in inputs"
    rows = list(csv.DictReader(open(batch)))
    items = [(r["image_id"].strip(), idx[r["label"].strip()]) for r in rows] + random.sample(train, 30000)
    epochs, lr = 5, 0.002
    print(f"retrain: {len(rows)} batch rows + 30000 from train.txt")
else:
    items, epochs, lr = train, 16, 0.02
    print("first run: all of train.txt")

train_dl, test_dl = loader(items, train_tf, True), loader(test, test_tf, False)
crit = nn.CrossEntropyLoss(label_smoothing=0.1)
opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_dl), pct_start=0.1)
scaler = torch.amp.GradScaler()


def run_epoch(net):
    net.train()
    start = time.time()
    for x, y in train_dl:
        x = x.to(dev, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = crit(net(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
    torch.cuda.synchronize()
    return time.time() - start, loss.item()


@torch.no_grad()
def evaluate():
    multi.eval()
    correct = 0
    for x, y in test_dl:
        x = x.to(dev, non_blocking=True, memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            correct += (multi(x).argmax(1).cpu() == y).sum().item()
    return correct / len(test)


times = []
for e in range(epochs):
    # first run: epoch 2 uses 1 GPU, the rest use both (epoch 1 warms the file cache)
    one_gpu = not ckpt and e == 1
    sec, loss = run_epoch(model if one_gpu else multi)
    times.append(sec)
    print(f"epoch {e + 1}/{epochs} gpus={1 if one_gpu else torch.cuda.device_count()} time={sec:.1f}s loss={loss:.3f}")

if not ckpt:
    print(f"1-GPU epoch: {times[1]:.1f}s | 2-GPU epoch: {times[2]:.1f}s | speedup: {times[1] / times[2]:.2f}x")

acc = evaluate()
minutes = round((time.time() - t0) / 60, 1)
old = json.load(open(ckpt.parent / "metrics.json")) if ckpt else None
metrics = {
    "accuracy": round(acc, 4),
    "model_version": old["model_version"] if old else "build-0",
    "trained_on_batch": batch.stem if ckpt else "none",
    "gpus": old["gpus"] if old else torch.cuda.device_count(),
    "train_minutes": old["train_minutes"] if old else minutes,
    "student_id": STUDENT_ID,
}
torch.save({"classes": classes, "state_dict": model.state_dict()}, OUT / "model.pt")
json.dump(metrics, open(OUT / "metrics.json", "w"))
print(f"total minutes: {minutes}")
print(json.dumps(metrics))
