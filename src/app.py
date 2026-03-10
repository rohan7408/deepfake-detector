import os
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from facenet_pytorch import MTCNN
from PIL import Image
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)
# Configure large file uploads if needed
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024 # 50 MB max limit

# Global variables for model and device
device = None
model = None
mtcnn = None
data_transforms = None

def init_model():
    global device, model, mtcnn, data_transforms
    print("Initializing model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = os.path.join(os.path.dirname(__file__), "..", "models", "deepfake_resnet18.pth")

    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    mtcnn = MTCNN(keep_all=False, device=device, image_size=224, margin=20, min_face_size=60)

    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    print("Model initialized successfully!")

def analyze_video(video_path):
    print(f"Analyzing video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    frame_skip = 5 # Analyze every 5th frame for faster web response
    total_frames = 0
    fake_count = 0
    real_count = 0
    confidence_sum = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if total_frames % frame_skip == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                boxes, _ = mtcnn.detect(frame_rgb)
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = [int(b) for b in box]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame_rgb.shape[1], x2), min(frame_rgb.shape[0], y2)
                        
                        face_img = frame_rgb[y1:y2, x1:x2]
                        if face_img.size == 0:
                            continue
                            
                        pil_img = Image.fromarray(face_img)
                        input_tensor = data_transforms(pil_img).unsqueeze(0).to(device)

                        with torch.no_grad():
                            outputs = model(input_tensor)
                            probs = torch.nn.functional.softmax(outputs, dim=1)
                            conf, preds = torch.max(probs, 1)

                        is_real = preds.item() == 1
                        if is_real:
                            real_count += 1
                        else:
                            fake_count += 1
                            
                        confidence_sum += conf.item()
            except Exception as e:
                print(f"Error processing frame: {e}")

        total_frames += 1

    cap.release()

    total_faces = fake_count + real_count
    if total_faces == 0:
        return {"error": "No faces detected in the video."}

    avg_confidence = confidence_sum / total_faces
    percentage_fake = (fake_count / total_faces) * 100
    
    is_fake = percentage_fake > 50

    return {
        "is_fake": is_fake,
        "confidence": avg_confidence,
        "fake_percentage": percentage_fake,
        "real_percentage": 100 - percentage_fake,
        "total_faces_analyzed": total_faces
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400
        
    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    if file and file.filename.endswith('.mp4'):
        # Save file to a temporary location
        uploads_dir = os.path.join(os.path.dirname(__file__), 'uploads')
        os.makedirs(uploads_dir, exist_ok=True)
        
        # Use werkzeug.utils.secure_filename in standard environments, but to be entirely safe without importing:
        filename = "".join([c for c in file.filename if c.isalpha() or c.isdigit() or c in (' ', '.', '_', '-')]).rstrip()
        filepath = os.path.join(uploads_dir, filename)
        
        file.save(filepath)
        
        # Analyze
        try:
            results = analyze_video(filepath)
            # Clean up
            os.remove(filepath)
            return jsonify(results)
        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({"error": str(e)}), 500
            
    return jsonify({"error": "Invalid file type. Only .mp4 allowed"}), 400

if __name__ == '__main__':
    # Initialize the heavy PyTorch model once before the server starts accepting requests
    init_model()
    # Run server
    app.run(debug=True, host='0.0.0.0', port=5001)
