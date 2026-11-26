import cv2
import numpy as np
import pytesseract
from pytesseract import Output

# Windows ke liye Tesseract ka default path (agar PATH mein add nahi hai toh)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def create_sample_image(filename="sample_invoice.png"):
    """Testing ke liye ek clean sample image banata hai."""
    img = np.ones((220, 650, 3), dtype=np.uint8) * 255
    cv2.putText(img, "DECODELABS AI INTERNSHIP", (40, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
    cv2.putText(img, "PROJECT 4: OPTIC NERVE OCR", (40, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.imwrite(filename, img)
    return filename


def run_ocr_pipeline(image_path):
    # 1. Input Image Load karein
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image nahi mili: {image_path}")

    # 2. Pre-Processing Pipeline (PDF Gatekeeper Rule #2)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # Pre-processed image save karein (Visual Confirmation ke liye)
    cv2.imwrite("preprocessed_output.png", thresh)

    # 3. OCR Execution with PSM Mode 6 (Single uniform block of text)
    custom_config = r"--oem 3 --psm 6"
    data = pytesseract.image_to_data(thresh, config=custom_config, output_type=Output.DICT)

    # 4. 80% Confidence Filter (PDF Gatekeeper Rule #3)
    CONFIDENCE_THRESHOLD = 80.0
    extracted_words = []
    confidences = []

    print("\n--- Detection Results (Confidence >= 80%) ---")
    for i in range(len(data["text"])):
        word = data["text"][i].strip()
        conf = float(data["conf"][i])

        if word and conf >= CONFIDENCE_THRESHOLD:
            extracted_words.append(word)
            confidences.append(conf)
            print(f"Detected: '{word}' | Confidence: {conf:.2f}%")

            # Visual Confirmation: Bounding box draw karein
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 200, 0), 2)

    cv2.imwrite("final_detected_output.png", image)

    # 5. Final Output Summary
    final_text = " ".join(extracted_words)
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    print("\n--- Final Validated Output ---")
    print(f"Extracted Text : {final_text}")
    print(f"Average Score  : {avg_conf:.2f}%")
    print("Saved Visuals  : preprocessed_output.png, final_detected_output.png")


if __name__ == "__main__":
    sample_file = create_sample_image()
    run_ocr_pipeline(sample_file)