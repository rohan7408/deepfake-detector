import os
import cv2
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm

def extract_faces(video_path, output_dir, mtcnn, frame_skip=10, max_frames=50):
    """
    Extracts faces from a video and saves them as images.
    :param video_path: Path to the input video.
    :param output_dir: Directory to save the extracted face images.
    :param mtcnn: MTCNN face detector instance.
    :param frame_skip: Process every Nth frame.
    :param max_frames: Maximum number of face images to extract per video.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    extracted_count = 0
    current_frame = 0

    while True:
        ret, frame = cap.read()
        if not ret or extracted_count >= max_frames:
            break

        if current_frame % frame_skip == 0:
            # Convert BGR (OpenCV) to RGB (MTCNN expects RGB)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect face
            try:
                # mtcnn returns the cropped face directly when passed a list or numpy array
                face = mtcnn(frame_rgb)
                if face is not None:
                    # Save the face image
                    # The output is a PyTorch tensor, need to convert to PIL or numpy to save
                    # facenet_pytorch MTCNN has a 'save_path' argument to crop directly
                    save_path = os.path.join(output_dir, f"{video_name}_frame{current_frame}.jpg")
                    mtcnn(frame_rgb, save_path=save_path)
                    extracted_count += 1
            except Exception as e:
                # Sometimes MTCNN throws errors on weird frames
                print(f"Error processing frame {current_frame} of {video_path}: {e}")

        current_frame += 1

    cap.release()
    print(f"Extracted {extracted_count} faces from {video_name}")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize MTCNN
    # image_size=224 is required for ResNet18
    mtcnn = MTCNN(keep_all=False, device=device, image_size=224, margin=20, min_face_size=60)

    dataset_dir = r"c:\Users\dell\Downloads\Phone Link\dataset"
    output_base_dir = r"c:\Users\dell\Downloads\Phone Link\dataset\deepfake_detector\data\train"

    for label in ['fake', 'real']:
        input_dir = os.path.join(dataset_dir, label)
        output_dir = os.path.join(output_base_dir, label)
        
        if not os.path.exists(input_dir):
            print(f"Directory not found: {input_dir}")
            continue

        print(f"Processing '{label}' videos...")
        video_files = [f for f in os.listdir(input_dir) if f.endswith('.mp4')]
        
        for video_file in tqdm(video_files):
            video_path = os.path.join(input_dir, video_file)
            extract_faces(video_path, output_dir, mtcnn)

if __name__ == "__main__":
    main()
