import os
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from facenet_pytorch import MTCNN
from PIL import Image
import argparse

def test_video(video_path, model_path, mtcnn, device):
    print(f"Testing video: {video_path}")
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return

    # Load the trained model
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Image transformations based on training config
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    cap = cv2.VideoCapture(video_path)
    frame_skip = 10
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
                # Detect face and get cropped tensor
                face_tensor = mtcnn(frame_rgb)
                
                if face_tensor is not None:
                    # Convert the detected face (which MTCNN outputs as a tensor) back to PIL image
                    # so we can run our standard torchvision transforms on it
                    # The alternative is to use the MTCNN's tensor, but we used ImageFolder (PIL) in training
                    # mtcnn returns tensor in range [-1, 1], we need to undo this or just use bounding boxes
                    
                    # Safer approach: get bounding boxes and crop manually
                    boxes, _ = mtcnn.detect(frame_rgb)
                    if boxes is not None:
                        for box in boxes:
                            x1, y1, x2, y2 = [int(b) for b in box]
                            # Clamp boxes to frame size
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

                            # Assume classes: 0 -> fake, 1 -> real (based on alphabetical order of data/train: fake, real)
                            is_real = preds.item() == 1
                            if is_real:
                                real_count += 1
                            else:
                                fake_count += 1
                                
                            confidence_sum += conf.item()
            except Exception as e:
                pass

        total_frames += 1

    cap.release()

    total_faces = fake_count + real_count
    if total_faces == 0:
        print("No faces detected in the video.")
        return

    print(f"\nResults for {os.path.basename(video_path)}:")
    print(f"Total faces analyzed: {total_faces}")
    print(f"Faces classified as REAL: {real_count}")
    print(f"Faces classified as FAKE: {fake_count}")
    
    avg_confidence = confidence_sum / total_faces
    percentage_fake = (fake_count / total_faces) * 100

    print(f"Average Model Confidence: {avg_confidence:.2f}")
    if percentage_fake > 50:
        print(f"FINAL DECISION: DEEPFAKE DETECTED ({percentage_fake:.1f}% fake faces)")
    else:
        print(f"FINAL DECISION: REAL VIDEO ({(100-percentage_fake):.1f}% real faces)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test a video for deepfake")
    parser.add_argument('--video', type=str, required=True, help="Path to the mp4 video")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = r"c:\Users\dell\Downloads\Phone Link\dataset\deepfake_detector\models\deepfake_resnet18.pth"
    
    mtcnn = MTCNN(keep_all=False, device=device, image_size=224, margin=20, min_face_size=60)
    
    test_video(args.video, model_path, mtcnn, device)
