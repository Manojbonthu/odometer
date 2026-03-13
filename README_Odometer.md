# 🚗 Odometer KM Reader v10 — Full Project Documentation

---

## 📌 Problem Statement

Vehicles are one of the most important assets in daily life. Knowing the **total distance
travelled (odometer reading)** is critical for:

- 🔧 Predicting vehicle maintenance schedules
- 💰 Used car valuation and fraud detection
- 🚕 Fleet management and fuel cost tracking
- 📋 Insurance claims and legal documentation

**The Problem:** Odometer readings exist only as physical displays on dashboards.
Reading them manually from photos is:
- Time-consuming at scale (fleet management)
- Error-prone (human mistakes)
- Impossible to automate without AI

**Different vehicles have completely different dashboard designs** — mechanical rollers,
LCD digital displays, LED panels, blue backlit screens — making a single OCR approach fail.

**Our Solution:** An AI pipeline that automatically detects the dashboard type and applies
the best possible OCR strategy for that specific type — achieving accurate readings across
all major vehicle categories.

---

## 🧠 AI/ML Concepts Used

### 1. Computer Vision (OpenCV)
Used to analyze and preprocess images before OCR.

**Key techniques:**
- `CLAHE` (Contrast Limited Adaptive Histogram Equalization) — improves contrast in dark images
- `GaussianBlur` — removes noise before thresholding
- `AdaptiveThreshold` — converts image to black/white for digit extraction
- `HoughCircles` — detects circular gauges to identify dashboard structure
- `HSV Color Space Analysis` — detects orange, red, blue LED/LCD pixels
- `Contour Detection` — finds rectangular digit display regions

### 2. OCR — Optical Character Recognition (PaddleOCR)
The core AI engine that reads text/digits from images.

**Why PaddleOCR over Tesseract?**
| Feature | Tesseract | PaddleOCR |
|---|---|---|
| Accuracy on curved/LED text | Low | High |
| Multi-angle support | No | Yes |
| Speed | Fast | Fast |
| Handles dark backgrounds | Poor | Good |

PaddleOCR uses a **3-stage deep learning pipeline:**
- **Stage 1 — Detection:** Finds text regions using DBNet (segmentation model)
- **Stage 2 — Direction classifier:** Corrects rotated text
- **Stage 3 — Recognition:** Reads characters using CRNN (Convolutional Recurrent Neural Network)

### 3. Dashboard Type Classification (Rule-based Vision Classifier)
Before OCR, the system classifies the dashboard into 7 types using pixel statistics.

**Features analyzed:**
- Orange pixel density → Peugeot orange LED
- Blue pixel density → Hyundai/Maruti blue LCD
- Red pixel density in top bar → Peugeot top LED bar
- Number of circular gauges (HoughCircles)
- Brightness of bottom strip
- Image aspect ratio (portrait vs landscape)

### 4. Smart Candidate Selection (Consistency Scoring)
OCR runs multiple times on different crops and preprocessing modes.
Multiple candidate numbers are generated — the system picks the best one using:

- **Frequency consistency** — numbers that appear multiple times are more reliable
- **Confidence scoring** — PaddleOCR returns confidence (0-1) per reading
- **Value plausibility** — typical odometer ranges (300 km to 999,999 km)
- **Segmentation correction** — fixes common OCR errors (e.g. '6' read as '9')

### 5. Image Preprocessing Pipeline (8 Modes)
Each mode is optimized for a specific display type:

| Mode | Purpose |
|---|---|
| `prep_standard` | General grayscale + CLAHE + sharpening |
| `prep_inverted` | Dark background with bright digits |
| `prep_threshold` | Adaptive threshold for LCD panels |
| `prep_orange_led` | Extracts orange/amber HSV hue (Peugeot) |
| `prep_red_led` | Extracts red HSV hue |
| `prep_blue_lcd` | Extracts blue/cyan hue (Hyundai/Maruti) |
| `prep_otsu` | Automatic Otsu thresholding for LCD |
| `prep_high_upscale` | 3x upscaling for small dim digits |

---

## 🗂️ How the Pipeline Works (Step by Step)

```
INPUT IMAGE
     │
     ▼
┌─────────────────────┐
│  Step 1: Downscale  │  → Images > 800px wide are resized (10x faster OCR)
└─────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  Step 2: Type Detection  │  → Classify dashboard into TYPE A-G
│  (OpenCV pixel analysis) │     using color, brightness, circle detection
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  Step 3: ROI Cropping    │  → Crop the specific region where
│  (Type-specific)         │     odometer digits appear for this type
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  Step 4: Preprocessing   │  → Apply 4 preprocessing modes
│  (8 available modes)     │     best suited for this dashboard type
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  Step 5: PaddleOCR       │  → Run deep learning OCR on each
│  (CRNN + DBNet)          │     preprocessed region crop
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  Step 6: Candidate Pool  │  → Collect all detected numbers
│  (Multi-run results)     │     with confidence scores
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  Step 7: Smart Selection │  → Pick best candidate using
│  (Consistency scoring)   │     frequency + confidence + plausibility
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  Step 8: Annotated UI    │  → Show result on image with
│  (Gradio interface)      │     colored bounding box + km reading
└──────────────────────────┘
     │
     ▼
OUTPUT: "Odometer: 39,530 km"
```

---

## 🚘 Dashboard Types Supported

| Type | Vehicle Examples | Display Style |
|---|---|---|
| **TYPE A** | Maruti Suzuki, Hyundai (older) | Blue LCD strip, center-bottom |
| **TYPE B** | Peugeot 206, 207 | Orange/amber LED, vertical center panel |
| **TYPE C** | Chevrolet Beat, Cruze | Square LCD/LED center panel |
| **TYPE D** | Peugeot 306, 307 | Red/orange LED top bar |
| **TYPE E** | Hyundai i20, Creta | Large blue backlit center LCD |
| **TYPE F** | Old/classic cars | Dim LCD bottom strip |
| **TYPE G** | Portrait / unknown | Generic fallback |

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| **OCR Engine** | PaddleOCR 2.7.3 | Read digits from image |
| **Image Processing** | OpenCV 4.9 | Preprocess, crop, detect regions |
| **Array Operations** | NumPy 1.26 | Image matrix operations |
| **UI Framework** | Gradio | Web interface for upload & result |
| **Python** | 3.10+ | Core language |
| **Platform** | Google Colab | Free GPU/CPU runtime |

---

## 🚀 How to Run

### On Google Colab:
1. Open `Odometer_Reader_OpenCV_EasyOCR.ipynb` in Colab
2. Run Cell 1 (install dependencies)
3. Restart runtime when prompted
4. Run Cell 3 onwards
5. Upload dashboard image in the Gradio UI
6. Click **"Read Odometer"**

---

## 📊 Example Results

| Image | Dashboard Type | Expected KM | Notes |
|---|---|---|---|
| Maruti physical dial | TYPE A | 39,530 km | Mechanical roller |
| Toyota Corolla modern | TYPE E | 8,078 km | ODO label in LCD |
| Night shot digital | TYPE E | 499 km | Bright LCD box |
| Illustration dark | TYPE G | 2,915 km | Roller display |
| Peugeot LED style | TYPE B | 35,758 km | Orange LED |

---

## ⚠️ Limitations

- Very blurry or glare-heavy images may fail
- Partially cropped odometer displays reduce accuracy
- Images taken at extreme angles (>45°) may misclassify type
- Works best with images > 640px wide

---

## 🔮 Future Improvements

- YOLOv8 object detection to locate odometer box precisely
- Train custom digit recognition model on odometer fonts
- Support for video input (frame-by-frame analysis)
- Mobile app integration
- Fleet management API with database storage
