import os
import cv2
import torch
import numpy as np
from transnetv2_pytorch import TransNetV2

# ====== CẤU HÌNH ======
VIDEO_PATH = "/Users/hongthai/AIC/video/L01_V002.mp4"
WEIGHTS_PATH = "transnetv2-pytorch-weights.pth"
OUTPUT_FRAMES_DIR = "output_keyframes_L01_V002"
THRESHOLD = 0.5
DEVICE = "cpu"  
BATCH_SIZE = 1000  

# ====== TẢI MÔ HÌNH ======
print("Đang tải mô hình TransNetV2...")
model = TransNetV2()
state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()
print(" Mô hình đã sẵn sàng.")

# ====== ĐỌC VIDEO VÀ DỰ ĐOÁN THEO BATCH ======
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_buffer = []
original_frame_indices = []
frame_index = 0
cut_indices = []

print(f"📽️ Đang xử lý video theo batch {BATCH_SIZE} frames...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    resized = cv2.resize(frame, (48, 27))
    frame_buffer.append(resized)
    original_frame_indices.append(frame_index)

    if len(frame_buffer) == BATCH_SIZE:
        print(f"Đang xử lý batch tại frame {frame_index}...")
        batch_np = np.stack(frame_buffer)  # [N, 27, 48, 3]
        frames_tensor = torch.from_numpy(batch_np).unsqueeze(0).to(DEVICE).to(torch.uint8)  # [1, N, 27, 48, 3]

        with torch.no_grad():
            preds, _ = model(frames_tensor)
            batch_predictions = preds[0, :, 0].cpu().numpy()

        for i, p in enumerate(batch_predictions):
            if p > THRESHOLD:
                cut_indices.append(original_frame_indices[i])

        frame_buffer.clear()
        original_frame_indices.clear()

    frame_index += 1

# ====== XỬ LÝ BATCH CUỐI ======
if len(frame_buffer) > 0:
    print("Đang xử lý batch cuối...")
    batch_np = np.stack(frame_buffer)
    frames_tensor = torch.from_numpy(batch_np).unsqueeze(0).to(DEVICE).to(torch.uint8)

    with torch.no_grad():
        preds, _ = model(frames_tensor)
        batch_predictions = preds[0, :, 0].cpu().numpy()

    for i, p in enumerate(batch_predictions):
        if p > THRESHOLD:
            cut_indices.append(original_frame_indices[i])

cap.release()

# ====== LƯU KEYFRAMES ======
print(f"Phát hiện {len(cut_indices)} cảnh chuyển (keyframes).")
print("Đang lưu keyframes...")

os.makedirs(OUTPUT_FRAMES_DIR, exist_ok=True)
cap = cv2.VideoCapture(VIDEO_PATH)
saved_count = 0
frame_id = 0
cut_set = set(cut_indices)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_id in cut_set:
        out_path = os.path.join(OUTPUT_FRAMES_DIR, f"keyframe_{frame_id}.jpg")
        cv2.imwrite(out_path, frame)
        saved_count += 1
    frame_id += 1
cap.release()

print(f"Đã lưu {saved_count} keyframes vào: {OUTPUT_FRAMES_DIR}")
