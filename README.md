# 🦺 PPE Detection Using YOLOv8

![PPE Detection Using YOLOv8](assets/banner.png)

Real-time detection of Personal Protective Equipment (PPE) using a custom-trained **YOLOv8** model. This project monitors safety compliance by detecting helmets and safety vests in live webcam footage.

---

## 🚀 Features
- **Real-time webcam inference** with YOLOv8
- Detects PPE-related classes:
  - **hardhat**
  - **no-hardhat**
  - **person**
  - **safety-vest-blue**
  - **safety-vest-green**
  - **safety-vest-orange**
  - **safety-vest-yellow**
- **Class-specific bounding box colors**
- Simple **press `Q` to quit** workflow

---

## 📂 Repository Structure
```text
PPE-yolo-object-detection/
├─ PPE_DetectionYoloV8.py
├─ README.md
├─ .gitignore
└─ assets/
   └─ banner.png
```

> **Note:** Model weights (e.g., `*.pt`) and large media files (e.g., `*.mp4`, `*.mkv`) should be excluded via `.gitignore`.

---

## 🧠 Model
This project uses a **custom YOLOv8** weights file (example: `best_m.pt`).

### Where to place the weights
Place your weights in the project folder (recommended):
```text
PPE-yolo-object-detection/
└─ best_m.pt
```

### Update the model path in code
Edit the following line inside `PPE_DetectionYoloV8.py`:
```python
model = YOLO(r"C:\\path\\to\\best_m.pt")
```

---

## 🛠️ Installation
### 1) Clone the repository
```bash
git clone https://github.com/awrizwan/PPE-yolo-object-detection.git
cd PPE-yolo-object-detection
```

### 2) Create a virtual environment (optional but recommended)
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

### 3) Install dependencies
```bash
pip install ultralytics opencv-python numpy
```

---

## ▶️ Run (Webcam)
```bash
python PPE_DetectionYoloV8.py
```
- Press **`Q`** to quit.

---

## ⚙️ Configuration Tips
### Use a different camera index
If you have multiple cameras, change:
```python
cap = cv2.VideoCapture(0)
```
to `1`, `2`, etc.

### Improve performance
- Use a smaller model (e.g., `yolov8n`) or a smaller custom checkpoint.
- Resize frames before inference if your device is slow.

---

## 📸 Add Sample Outputs (Recommended)
1. Create a folder `sample_images/`
2. Add a few screenshots (PNG/JPG)
3. Reference them in this README:
```markdown
## 📸 Sample Outputs

![Detection Example](sample_images/detection1.png)
```

---

## 🔐 .gitignore (Recommended)
Ensure you ignore large files such as:
```gitignore
# weights
*.pt
*.onnx

# YOLO outputs
runs/

# videos
*.mp4
*.mkv

# caches
__pycache__/
*.pyc
```

---

## 🤝 Contributing
Pull requests are welcome. If you improve inference speed, add tracking, or enhance the UI, feel free to open a PR.

---

## 📜 License
MIT License.

---

## 🙋 Author
**Rizwan Wahab**  
GitHub: https://github.com/awrizwan
