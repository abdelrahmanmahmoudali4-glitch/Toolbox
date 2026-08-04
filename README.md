هذا ملف **README.md** متكامل واحترافي باللغة الإنجليزية (مع تنسيق رائع ومُنسق بالكامل للرفع المباشر على **GitHub**). الملف يغطي كافة جوانب التطبيق من المميزات التقنية، الخوارزميات، طريقة التثبيت، والتشغيل.

---

```markdown
# 🖼️ Image Processing Toolbox (Desktop Application)

A comprehensive, desktop-based **Image Processing & Analysis Toolbox** built with **Python**, **Tkinter**, **OpenCV**, and **PIL**. Designed with a modern UI featuring **Light/Dark mode support**, this application provides standard spatial domain processing, frequency domain filtering, image compression (including a custom Huffman implementation), OCR text extraction, and quantitative image quality metrics.

---

## ✨ Key Features

### 🎨 Modern UI & Experience
* **Dual Theme Support:** Seamlessly toggle between **Light Mode** and **Dark Mode**.
* **Glassmorphism-inspired Layout:** Clean sidebar navigation, responsive canvas, and dynamic hover effects.
* **Interactive Workspace:** Crop tool, full-screen image focus mode, and interactive tooltips.
* **Real-time Histogram:** Live histogram visualization with average intensity and dynamic range calculations.
* **Undo / Redo Architecture:** Full state-history tracking for effortless experimentation.

---

## 🛠️ Technical Capabilities & Algorithms

### 1. 📂 Image I/O & Custom Compression
* **Formats Supported:** Load/Save JPG, PNG, TIFF, BMP, WEBP, and custom `.huff` binary files.
* **Lossy & Lossless Compression:** JPEG quality control and PNG compression level selection.
* **Custom Huffman Coding:**
  * Custom binary encoding/decoding engine built from scratch (`.huff` file format).
  * Priority queue-based Huffman Tree construction (`heapq`).
  * Bit-level padding, binary packing, and file header serialization using `pickle`.
  * Real-time Compression Ratio (CR) calculation.

---

### 2. ✨ Spatial Enhancement & Filters
* **Point Transformations:** Negative, Log, Inverse Log, Power-Law (Gamma Correction), and Bit-Plane Slicing (Bits 0–7).
* **Thresholding Suite:** Global, Binary, Binary Inverted, To-Zero, Truncate, **Otsu Auto-Thresholding**, and **Adaptive Mean Thresholding**.
* **Contrast Operations:** Contrast Stretching, Contrast Adjustment, and Histogram Equalization.
* **Smoothing Kernels:** Averaging, Gaussian, Pyramidal, Circular, and Cone spatial convolution matrices.
* **Edge Detection & Sharpening:** Sobel, Laplacian, Canny Edge Detection, Laplacian of Gaussian (LoG), and PIL Sharpening.

---

### 3. 🖼️ Image Restoration & Denoising
* **Noise Injection:** Standalone **Salt & Pepper** noise generator with adjustable density and ratio.
* **Non-Linear Filters:** Median, Min, and Max neighborhood filtering.
* **Morphological Operations:** Erosion, Dilation, **Morphological Opening**, and **Morphological Closing**.
* **Gaussian Denoising:** Radius-controlled Gaussian Blur.

---

### 4. 📐 Geometric Transformations
* **Affine Transformations:** Translation $(\Delta x, \Delta y)$, Scaling $(S_x, S_y)$, and Skewing/Shearing.
* **Rotation:** Arbitrary rotation angles $(-360^\circ \text{ to } +360^\circ)$ with automatic canvas expansion.
* **Reflections:** Axis-aligned reflections across X-axis, Y-axis, or combined X & Y axes.

---

### 5. 🌊 Frequency Domain Processing (DFT)
* **Discrete Fourier Transform:** Implemented using OpenCV Fast Fourier Transform (`cv2.dft`) and FFT shift.
* **Frequency Filters:**
  * Ideal Low Pass Filter (ILPF) & Ideal High Pass Filter (IHPF)
  * Gaussian Low Pass Filter (GLPF) & Gaussian High Pass Filter (GHPF)
* Custom cutoff frequency $(D_0)$ configuration with inverse DFT magnitude normalization.

---

### 6. 📊 Analytics, Quality Metrics & OCR
* **Optical Character Recognition (OCR):** Tesseract OCR integration with multi-language support (English & Arabic reshaping via `arabic-reshaper` and `python-bidi`).
* **Quantitative Quality Metrics:** Real-time computation comparing original vs modified image:
  * **RMSE** (Root Mean Square Error)
  * **PSNR** (Peak Signal-to-Noise Ratio in dB)
  * **SNR** (Signal-to-Noise Ratio in dB)
* **Memory Analytics:** RAM footprint estimation vs Disk file size tracking.

---

## 🚀 Installation & Setup

### Prerequisites
Make sure you have **Python 3.8+** installed on your system.

### 1. Clone the Repository
```bash
git clone https://github.com/abdelrahmanmahmoudali4-glitch/Toolbox.git
cd Image-Processing-Toolbox

```

### 2. Install Dependencies

```bash
pip install numpy pillow opencv-python pytesseract arabic-reshaper python-bidi

```

> **Note for OCR (Tesseract):**
> To use the OCR feature, ensure **Tesseract-OCR** is installed on your operating system and added to your system PATH.

---

## 💻 How to Run

Execute the main script from your terminal:

```bash
python main.py

```

---

## 🛠️ Tech Stack

* **Language:** Python 3
* **GUI Framework:** Tkinter / ttk
* **Computer Vision & Image Processing:** OpenCV (`cv2`), PIL (Pillow), NumPy
* **OCR & Text:** PyTesseract, Arabic Reshaper, Python-Bidi
* **Data Structures:** Priority Queues (`heapq`), Pickle, Collections
