import io, json
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms as T

ckpt = torch.load("model.pt", map_location="cpu")
classes = ckpt["classes"]
model = models.resnet50(num_classes=len(classes))
model.load_state_dict(ckpt["state_dict"])
model.eval()
metrics = json.load(open("metrics.json"))

tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

app = FastAPI()


@app.get("/accuracy")
def accuracy():
    return metrics


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(image.file.read()))
        img.draft("RGB", (256, 256))  # same decode as in training
        x = tf(img.convert("RGB")).unsqueeze(0)
    except Exception:
        raise HTTPException(400, "not a valid image")
    with torch.no_grad():
        conf, i = model(x).softmax(1)[0].max(0)
    return {"label": classes[i], "confidence": round(conf.item(), 4)}
