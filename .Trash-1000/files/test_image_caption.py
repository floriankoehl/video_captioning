#!/usr/bin/env python3
"""
Test image captioning on static images.
Usage: python src/test_image_caption.py <image_path>
"""

import sys
import cv2
from captioner import ImageCaptioner

def main():
    if len(sys.argv) != 2:
        print("Usage: python src/test_image_caption.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not load image {image_path}")
        sys.exit(1)

    captioner = ImageCaptioner()
    caption, elapsed = captioner.caption(frame)
    print(f"Caption: {caption} (took {elapsed:.2f}s)")

if __name__ == "__main__":
    main()