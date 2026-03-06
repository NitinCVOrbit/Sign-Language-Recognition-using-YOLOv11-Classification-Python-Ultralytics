import os                  # For directory and file handling
import cv2                 # OpenCV for image processing and display
import random              # To randomly select folders and images
import numpy as np         # Numerical operations (not heavily used here)
from ultralytics import YOLO  # YOLO model from Ultralytics
from PIL import Image      # PIL (not directly used, but kept if needed later)

# # ---------------------------------------------------------
# # Load trained YOLO classification model
# # ---------------------------------------------------------
model = YOLO('best.pt')    # Load the YOLO model weight

# ---------------------------------------------------------
# Define directories
# ---------------------------------------------------------
test_dir = "test"                  # Folder containing test images
alphabet_dir = "alphabet_label"    # Folder containing label images (A.png, B.png, etc.)
folders = os.listdir(test_dir)     # List all subfolders inside test directoryA

# ---------------------------------------------------------
# Load background imageQ
# ---------------------------------------------------------
frame = cv2.imread('bg.png')       # Read background image

# Check if background image exists
if frame is None:
    raise FileNotFoundError("Background image 'bg.png' not found!")

# ---------------------------------------------------------
# Main loop
# ---------------------------------------------------------
while True:
    cv2.imshow('Sign_Language_Classification', frame)  # Display background frame
    key = cv2.waitKey(0) & 0xFF     # Capture key press

    # -----------------------------------------------------
    # Press 'S' to show a random sign and prediction
    # -----------------------------------------------------
    if key in [ord('S'), ord('s')]:
        print('\nS Pressed ==> Random Selection Image..\n')
        
        # Randomly select a subfolder (sign class)
        sub_fld = random.choice(folders)
        alphabet_path = os.path.join(test_dir, sub_fld)

        # Get all images from selected folder
        images = os.listdir(alphabet_path)

        # Randomly select one image
        img_path = os.path.join(alphabet_path, random.choice(images))

        # Read and resize the selected image
        img = cv2.imread(img_path)
        img = cv2.resize(img, (448, 446))

        # -------------------------------------------------
        # Perform YOLO classification
        # -------------------------------------------------
        results = model(img)                    # Run inference
        cls_id = int(results[0].probs.top1)     # Get predicted class ID
        label = results[0].names[cls_id]        # Get class label name

        # -------------------------------------------------
        # Load corresponding alphabet label image
        # -------------------------------------------------
        label_img_path = os.path.join(alphabet_dir, f"{label}.png")
        label_img = cv2.imread(label_img_path)

        # If label image does not exist, skip this iteration
        if label_img is None:
            print(f"Label image for '{label}' not found at {label_img_path}")
            continue

        # # Resize label image
        label_img = cv2.resize(label_img, (213, 237))

        # -------------------------------------------------
        # Overlay images onto background frame
        # -------------------------------------------------
        # Check if background is large enough
        if frame.shape[0] >= 601 and frame.shape[1] >= 1210:
            
            # Place input sign image on background
            frame[155:601, 495:943] = img
            
            # Place predicted alphabet image on background
            frame[274:511, 997:1210] = label_img
        else:
            print("⚠️ Background image is too small for overlay regions.")

        cv2.imshow('Sign_Language_Classification', frame)

    # -----------------------------------------------------
    # Press 'Q' to quitq
    # -----------------------------------------------------
    elif key in [ord('Q'), ord('q')]:
        print('\nQ Pressed ==> Close Window..\n')
        break

    # -----------------------------------------------------
    # Default message
    # -----------------------------------------------------
    else:
        print('\nPress S to Start or Q to Stop......\n')

# ---------------------------------------------------------
# Cleanup
# ---------------------------------------------------------
cv2.destroyAllWindows()    # Close all OpenCV windows
