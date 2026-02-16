import cv2
import os
from src.recognizer import recognize


# =========================
# CONFIG: images to test
# =========================
TEST_IMAGES = [
    "data/Test/Dhruvit/3.jpg",
    "data/Test/Mridul/3.jpeg",
    "data/Test/Prachi/3.jpg",
    "data/Test/Priyansh/3.jpg",
    "data/Test/Diya Baweja/3.jpeg",
    "data/Test/Pranjal Amulani/3.jpeg",
    "data/Test/Komal Sharma/3.jpg",
    "data/Test/Unknown/3.jpeg",
]

# =========================
# Run Recognition
# =========================
def main():
    print("\n===== FACE RECOGNITION CHECK =====\n")

    for img_path in TEST_IMAGES:
        if not os.path.exists(img_path):
            print(f"[ERROR] File not found: {img_path}")
            continue

        name, dist = recognize(img_path)

        label = f"{name} | dist={dist:.3f}" if dist is not None else name
        print(f"[INFO] {img_path} -> {label}")

        image = cv2.imread(img_path)
        cv2.putText(
            image,
            label,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Recognition Result", image)
        cv2.waitKey(0)

    cv2.destroyAllWindows()
    print("\n===== TEST COMPLETED =====\n")


if __name__ == "__main__":
    main()
