"""
Generate synthetic test signature images for verification testing.
Creates 3 images:
  - signature1.png          (cursive-style signature)
  - signature1_rotated.png  (same signature rotated ~5 degrees)
  - signature2.png          (completely different signature)
"""

import numpy as np
import cv2


def draw_signature_1(img):
    """Draw a cursive-style 'John Doe' signature."""
    h, w = img.shape[:2]
    pts = []
    # Generate a smooth cursive-like path
    for i in range(200):
        t = i / 200.0
        x = int(40 + t * (w - 80))
        y = int(h // 2 + 30 * np.sin(t * 6 * np.pi) + 15 * np.cos(t * 3 * np.pi))
        pts.append((x, y))
    # Draw the curve
    for i in range(1, len(pts)):
        thickness = max(1, int(2 + 1.5 * np.sin(i * 0.05)))
        cv2.line(img, pts[i - 1], pts[i], (0, 0, 0), thickness, cv2.LINE_AA)
    # Add a underline flourish
    start = (40, h // 2 + 50)
    end = (w - 80, h // 2 + 45)
    cv2.line(img, start, end, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def draw_signature_2(img):
    """Draw a completely different angular signature."""
    h, w = img.shape[:2]
    pts = []
    for i in range(200):
        t = i / 200.0
        x = int(50 + t * (w - 100))
        y = int(h // 2 + 25 * np.sin(t * 10 * np.pi) * (1 - t))
        pts.append((x, y))
    for i in range(1, len(pts)):
        thickness = max(1, int(3 - 1.5 * np.cos(i * 0.08)))
        cv2.line(img, pts[i - 1], pts[i], (0, 0, 0), thickness, cv2.LINE_AA)
    # Add sharp zigzag at the end
    zx, zy = pts[-1]
    for j in range(5):
        nx = zx + 8
        ny = zy + (15 if j % 2 == 0 else -15)
        cv2.line(img, (zx, zy), (nx, ny), (0, 0, 0), 2, cv2.LINE_AA)
        zx, zy = nx, ny
    return img


def rotate_image(img, angle):
    """Rotate image by given angle (degrees) with white background."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))
    return rotated


def main():
    canvas_size = (150, 400, 3)  # height, width, channels

    # Signature 1
    img1 = np.ones(canvas_size, dtype=np.uint8) * 255
    img1 = draw_signature_1(img1)
    cv2.imwrite("signature1.png", img1)
    print("Created: signature1.png")

    # Signature 1 rotated ~5 degrees
    img1_rot = rotate_image(img1, 5)
    cv2.imwrite("signature1_rotated.png", img1_rot)
    print("Created: signature1_rotated.png")

    # Signature 2 (completely different)
    img2 = np.ones(canvas_size, dtype=np.uint8) * 255
    img2 = draw_signature_2(img2)
    cv2.imwrite("signature2.png", img2)
    print("Created: signature2.png")

    print("\nAll test images generated successfully!")


if __name__ == "__main__":
    main()
