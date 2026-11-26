# DecodeLabs Project 4: Image & Text Recognition (OCR)

A Python-based Optical Character Recognition (OCR) pipeline built using **OpenCV** and **PyTesseract** as part of the DecodeLabs AI Industrial Training Kit (Batch 2026).

## Features Implemented
- **Image Pre-Processing:** Grayscale conversion, Gaussian Blur noise reduction, and Adaptive Thresholding.
- **Tesseract OCR Engine:** Configured with Page Segmentation Mode (`--psm 6`) for structured text extraction.
- **Confidence Filtering:** Enforces a strict **80% minimum confidence threshold** to eliminate false positives.
- **Visual Output:** Generates both the binary thresholded image and annotated bounding-box verification output.

## How to Run
```bash
pip install opencv-python pytesseract numpy
python ocr_recognition.py