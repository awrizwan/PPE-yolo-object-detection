import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO(r"C:\Users\Rizwan\Documents\Project\PPE_Detection\best_m.pt")

# Define class names
class_names = {
    0: 'hardhat',
    2: 'no-hardhat',
    4: 'person',
    6: 'safety-vest-blue',
    7: 'safety-vest-green',
    8: 'safety-vest-orange',
    9: 'safety-vest-yellow'
}

# Define class colors (BGR format)
class_colors = {
    0: (0, 255, 255),  # Cyan
    2: (255, 0, 0),    # Blue
    4: (0, 255, 0),    # Green
    6: (255, 255, 0),  # Yellow
    7: (0, 255, 0),    # Green
    8: (0, 165, 255),  # Orange
    9: (0, 255, 255)   # Cyan
}

# List of class IDs to detect
class_ids_to_detect = [0, 2, 4, 6, 7, 8, 9]

# Confidence threshold
confidence_threshold = 0.7

# Load the video file
video_path = r"C:\Users\Rizwan\Documents\Project\PPE_Detection\PPE_Video.mp4"
cap = cv2.VideoCapture(video_path)

# Get video properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Create VideoWriter object to save the processed video
output_path = 'output_video.mp4'
out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Perform object detection using YOLOv8
    results = model(frame)
    
    # Annotate frame with results
    for result in results:
        boxes = result.boxes.xyxy  # Bounding box coordinates
        scores = result.boxes.conf  # Confidence scores
        labels = result.boxes.cls  # Class labels
        
        for box, score, label in zip(boxes, scores, labels):
            confidence = float(score)
            if label not in class_ids_to_detect or confidence < confidence_threshold:
                continue
                
            x1, y1, x2, y2 = map(int, box)
            class_label = int(label)
            
            # Get the color for the current class
            color = class_colors.get(class_label, (0, 255, 0))  # Default to green if not found
            
            # Draw bounding box with the class-specific color
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            # Draw label with the same color
            label_text = f'{class_names[class_label]}: {confidence:.2f}'
            cv2.putText(frame, label_text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    
    # Write the frame to the output video
    out.write(frame)

    # Display the frame
    cv2.imshow('Object Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()
