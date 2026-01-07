import cv2
import csv
import os
import mediapipe as mp
import numpy as np

# Paths
DATASET_DIR = "dataset"
OUTPUT_CSV = "hand_landmarks.csv"

# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

# CSV header (63 landmarks + label)
header = []
for i in range(21):
    header.extend([f"x{i}", f"y{i}", f"z{i}"])
header.append("label")

rows = []

def process_folder(folder_name, label):
    folder_path = os.path.join(DATASET_DIR, folder_name)

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        image = cv2.imread(img_path)
        if image is None:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        if not results.multi_hand_landmarks:
            continue

        hand_landmarks = results.multi_hand_landmarks[0]
        row = []

        for lm in hand_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z])

        row.append(label)
        rows.append(row)

# Process datasets
process_folder("normal", 0)
process_folder("threat", 1)

# Save CSV
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

print("✅ Landmarks extracted successfully")
print(f"📄 Saved as {OUTPUT_CSV}")
print(f"📊 Total samples: {len(rows)}")
