from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import torch
from torchvision import transforms
from torchvision import datasets

from PIL import Image

import io
import uvicorn

import CNNModel as cnn


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


model = cnn.CNNModel()
model.load_state_dict(
    torch.load(
        "cnn_model.pth",
        map_location=device
    )
)
model.to(device)
model.eval()


dataset = datasets.ImageFolder(root="data/train")
class_names = dataset.classes


def predict_image(image):
    image = image.convert("RGB")
    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        prediction = model(image_tensor)
        probabilities = torch.softmax(prediction, dim=1)
        class_index = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][class_index].item() * 100
    predicted_class = class_names[class_index]

    return predicted_class, confidence


@app.post("/predict")

async def predict(
    file: UploadFile = File(...)
):

    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    predicted_class, confidence = predict_image(image)

    return {
        "filename": file.filename,
        "prediction": predicted_class,
        "confidence": f"{confidence:.2f}%"
    }


if __name__ == "__main__":

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )