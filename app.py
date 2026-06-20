
import base64
from io import BytesIO

from flask import Flask, render_template, jsonify, request, send_file
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__)

latest_prediction = {}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class_names = [
    "Bacterial Leaf Spot",
    "Downy Mildew",
    "Healthy Leaf",
    "Mosaic Disease",
    "Powdery Mildew"
]

MODEL_FILES = {
    "densenet": "models/DenseNet_model.pth",
    "efficientnet": "models/EfficientNet_model.pth",
    "mobilenet": "models/MobileNet_model.pth",
    "resnet": "models/resnet_model.pth",
}

DISEASE_INFO = {
    "Bacterial Leaf Spot": {
        "symptoms": "Brown or black spots appear on leaves.",
        "fertilizer": "Copper Oxychloride and Streptocycline"
    },
    "Downy Mildew": {
        "symptoms": "Yellow patches on leaves with fungal growth underneath.",
        "fertilizer": "Metalaxyl + Mancozeb, Ridomil Gold"
    },
    "Healthy Leaf": {
        "symptoms": "Leaf is healthy with no disease symptoms.",
        "fertilizer": "No treatment required"
    },
    "Mosaic Disease": {
        "symptoms": "Mosaic patterns, leaf curling and deformation.",
        "fertilizer": "Imidacloprid"
    },
    "Powdery Mildew": {
        "symptoms": "White powder-like coating on leaf surface.",
        "fertilizer": "Copper Oxychloride, Streptocycline, Neem Oil"
    }
}


def load_model(model_name):

    model_path = MODEL_FILES[model_name]

    if model_name == "densenet":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(
            model.classifier.in_features,
            5
        )

    elif model_name == "efficientnet":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            5
        )

    elif model_name == "mobilenet":
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            5
        )

    elif model_name == "resnet":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(
            model.fc.in_features,
            5
        )

    else:
        raise ValueError("Invalid model")

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device
        )
    )

    model = model.to(device)
    model.eval()

    return model


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(image, model):

    img = transform(image)
    img = img.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        probs = torch.softmax(output, dim=1)

        prob_values, predicted = torch.max(
            probs,
            1
        )

    predicted_idx = predicted.item()

    return (
        class_names[predicted_idx],
        prob_values.item()
    )


@app.route("/")
def index():

    return render_template(
        "index.html",
        models=list(MODEL_FILES.keys()),
        prediction=None,
        score=None,
        image_data=None,
        disease_info=None
    )


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "message": "No image uploaded"
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "message": "No image selected"
        }), 400

    model_name = request.form.get("model_name")

    if model_name not in MODEL_FILES:
        return jsonify({
            "message": "Invalid model"
        }), 400

    image = Image.open(
        file.stream
    ).convert("RGB")

    model = load_model(model_name)

    predicted_class, score = predict_image(
        image,
        model
    )

    buffer = BytesIO()
    image.save(buffer, format="JPEG")

    image_data = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    global latest_prediction

    latest_prediction = {
        "prediction": predicted_class,
        "confidence": round(score * 100, 2),
        "symptoms": DISEASE_INFO[predicted_class]["symptoms"],
        "fertilizer": DISEASE_INFO[predicted_class]["fertilizer"],
        "model": model_name
    }

    return render_template(
        "index.html",
        models=list(MODEL_FILES.keys()),
        prediction=predicted_class,
        score=score,
        image_data=image_data,
        disease_info=DISEASE_INFO[predicted_class]
    )


@app.route("/download-report")
def download_report():

    if not latest_prediction:
        return "Please run a prediction first."

    filename = "Leaf_Disease_Report.pdf"

    doc = SimpleDocTemplate(filename)

    styles = getSampleStyleSheet()

    elements = []

    elements.append(
        Paragraph(
            "Pumpkin Leaf Disease Detection Report",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            f"Model Used: {latest_prediction['model']}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Prediction: {latest_prediction['prediction']}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Confidence: {latest_prediction['confidence']}%",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Symptoms: {latest_prediction['symptoms']}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Recommended Treatment: {latest_prediction['fertilizer']}",
            styles["Normal"]
        )
    )

    doc.build(elements)

    return send_file(
        filename,
        as_attachment=True
    )


if __name__ == "__main__":
    app.run(debug=True)
