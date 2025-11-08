"""
Create a sample dataset for testing if you don't have the Google Drive dataset
This generates synthetic images with noise for quick testing
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def create_sample_images(num_images=20):
    """Create sample clean and noisy image pairs"""
    
    print("Creating sample dataset...")
    
    # Create directories
    os.makedirs('dataset/noisy', exist_ok=True)
    os.makedirs('dataset/original_png', exist_ok=True)
    
    for i in range(num_images):
        # Create a clean image with various patterns
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        
        # Random pattern type
        pattern_type = i % 4
        
        if pattern_type == 0:
            # Gradient
            for y in range(256):
                for x in range(256):
                    img[y, x] = [x, y, (x+y)//2]
        
        elif pattern_type == 1:
            # Checkerboard
            square_size = 32
            for y in range(256):
                for x in range(256):
                    if ((x // square_size) + (y // square_size)) % 2 == 0:
                        img[y, x] = [200, 200, 200]
                    else:
                        img[y, x] = [50, 50, 50]
        
        elif pattern_type == 2:
            # Circles
            img[:] = [100, 150, 200]
            cv2.circle(img, (128, 128), 80, (255, 100, 100), -1)
            cv2.circle(img, (128, 128), 50, (100, 255, 100), -1)
            cv2.circle(img, (128, 128), 20, (100, 100, 255), -1)
        
        else:
            # Random shapes
            img[:] = [np.random.randint(50, 150) for _ in range(3)]
            for _ in range(5):
                x1, y1 = np.random.randint(0, 256, 2)
                x2, y2 = np.random.randint(0, 256, 2)
                color = [np.random.randint(0, 255) for _ in range(3)]
                cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        
        # Add some text
        pil_img = Image.fromarray(img)
        draw = ImageDraw.Draw(pil_img)
        try:
            # Try to use a font, fall back to default if not available
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()
        draw.text((10, 10), f"Image {i+1}", fill=(255, 255, 255), font=font)
        img = np.array(pil_img)
        
        # Save clean image
        clean_path = f'dataset/original_png/image_{i:03d}.png'
        cv2.imwrite(clean_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        # Add noise
        noise_level = np.random.uniform(15, 35)
        noise = np.random.normal(0, noise_level, img.shape)
        noisy_img = np.clip(img + noise, 0, 255).astype(np.uint8)
        
        # Save noisy image
        noisy_path = f'dataset/noisy/image_{i:03d}.png'
        cv2.imwrite(noisy_path, cv2.cvtColor(noisy_img, cv2.COLOR_RGB2BGR))
        
        print(f"Created image pair {i+1}/{num_images}")
    
    print(f"\n✓ Sample dataset created!")
    print(f"  Clean images: dataset/original_png/")
    print(f"  Noisy images: dataset/noisy/")
    print(f"  Total pairs: {num_images}")
    print("\nYou can now train the models using:")
    print("  python train_models.py")

def main():
    print("="*60)
    print("Sample Dataset Generator")
    print("="*60)
    print("\nThis will create synthetic images for testing.")
    print("For better results, use real images from Google Drive.")
    print()
    
    num_images = input("How many image pairs to create? [default: 20]: ").strip()
    num_images = int(num_images) if num_images else 20
    
    create_sample_images(num_images)
    
    print("\n" + "="*60)
    print("Next Steps:")
    print("="*60)
    print("1. Train models: python train_models.py")
    print("2. Test models: python test_models.py")
    print("3. Run web app: python app.py")
    print("="*60)

if __name__ == "__main__":
    main()
