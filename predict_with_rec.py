import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import sys

# ===============================
# CONFIG
# ===============================
MODEL_PATH = "plant_disease_model.pth"
CLASSES_PATH = "classes.pth"
IMAGE_PATH = sys.argv[1]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# LOAD CLASSES
# ===============================
classes = torch.load(CLASSES_PATH, weights_only=True)
num_classes = len(classes)

# ===============================
# LOAD MODEL
# ===============================
model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model = model.to(device)
model.eval()

# ===============================
# IMAGE TRANSFORM
# ===============================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

image = Image.open(IMAGE_PATH).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# ===============================
# COMPLETE DISEASE DATABASE
# ===============================
disease_database = {

    # Apple
    "Apple___Black_rot": "Remove infected leaves and apply captan fungicide.",
    "Apple___Cedar_apple_rust": "Spray myclobutanil fungicide during early growth.",
    "Apple___Apple_scab": "Apply sulfur fungicide and prune infected branches.",
    "Apple___Healthy": "No disease detected. Maintain proper irrigation.",

    # Corn
    "Corn___Cercospora_leaf_spot": "Apply azoxystrobin fungicide and improve airflow.",
    "Corn___Common_rust": "Use mancozeb fungicide and resistant hybrids.",
    "Corn___Northern_Leaf_Blight": "Apply propiconazole fungicide.",
    "Corn___Healthy": "Crop healthy. Continue monitoring.",

    # Grape
    "Grape___Black_rot": "Apply lime sulfur spray and remove infected berries.",
    "Grape___Esca": "Prune infected vines and avoid water stress.",
    "Grape___Leaf_blight": "Apply copper-based fungicide.",
    "Grape___Healthy": "Vine healthy. Maintain irrigation schedule.",

    # Pepper
    "Pepper__bell___Bacterial_spot": "Apply copper-based bactericide weekly.",
    "Pepper__bell___Healthy": "Plant healthy. Maintain proper nutrition.",

    # Potato
    "Potato___Early_blight": "Remove infected leaves and apply chlorothalonil.",
    "Potato___Late_blight": "Apply copper fungicide every 7 days.",
    "Potato___Healthy": "Crop healthy. Continue monitoring.",

    # Tomato
    "Tomato___Bacterial_spot": "Use copper-based bactericide spray.",
    "Tomato___Early_blight": "Apply chlorothalonil fungicide weekly.",
    "Tomato___Late_blight": "Spray copper fungicide and avoid overhead irrigation.",
    "Tomato___Leaf_Mold": "Improve air circulation and apply fungicide.",
    "Tomato___Septoria_leaf_spot": "Remove infected leaves and apply fungicide.",
    "Tomato___Spider_mites": "Apply miticide spray and increase humidity.",
    "Tomato___Target_Spot": "Apply fungicide containing azoxystrobin.",
    "Tomato___Yellow_Leaf_Curl_Virus": "Remove infected plants immediately.",
    "Tomato___Mosaic_virus": "Remove infected plants and disinfect tools.",
    "Tomato___Healthy": "Plant healthy. Maintain balanced fertilization."
}

# ===============================
# PREDICTION
# ===============================
with torch.no_grad():
    outputs = model(image)
    probabilities = torch.softmax(outputs, dim=1)
    confidence, predicted = torch.max(probabilities, 1)

predicted_class = classes[predicted.item()]
confidence_value = round(confidence.item() * 100, 2)

# Clean display formatting
display_name = predicted_class.replace("___", " - ").replace("_", " ")

# Fetch treatment
treatment = disease_database.get(
    predicted_class,
    "Consult agricultural expert for detailed treatment."
)

# ===============================
# OUTPUT
# ===============================
print("\n================ DIAGNOSIS REPORT ================")
print("Disease Detected     :", display_name)
print("Model Confidence     :", f"{confidence_value}%")
print("\nRecommended Treatment:")
print(treatment)
print("==================================================")
