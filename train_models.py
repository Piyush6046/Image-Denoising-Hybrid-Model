"""
Script to train Deep Learning and Hybrid models
Run this script before using the web interface if you want to train models
"""

import os
import sys
from models.deep_learning_denoiser import DeepLearningDenoiser
from models.hybrid_denoiser import HybridDenoiser

def train_deep_learning_model(noisy_dir, clean_dir, epochs=50):
    """Train the Deep Learning model"""
    print("=" * 60)
    print("Training Deep Learning Model (U-Net)")
    print("=" * 60)
    
    denoiser = DeepLearningDenoiser()
    
    try:
        history = denoiser.train(noisy_dir, clean_dir, epochs=epochs, batch_size=8)
        
        # Save model
        model_path = 'trained_models/dl_model.h5'
        os.makedirs('trained_models', exist_ok=True)
        denoiser.save_model(model_path)
        
        print("\n" + "=" * 60)
        print("Deep Learning Model Training Complete!")
        print(f"Model saved to: {model_path}")
        print(f"Final Training Loss: {history['loss'][-1]:.4f}")
        print(f"Final Validation Loss: {history['val_loss'][-1]:.4f}")
        print("=" * 60)
        
        return True
    except Exception as e:
        print(f"Error training Deep Learning model: {e}")
        return False

def train_hybrid_model(noisy_dir, clean_dir, epochs=30):
    """Train the Hybrid model"""
    print("\n" + "=" * 60)
    print("Training Hybrid Model (FFT + Deep Learning)")
    print("=" * 60)
    
    denoiser = HybridDenoiser()
    
    try:
        history = denoiser.train(noisy_dir, clean_dir, epochs=epochs, batch_size=8)
        
        # Save model
        model_path = 'trained_models/hybrid_model.h5'
        os.makedirs('trained_models', exist_ok=True)
        denoiser.save_model(model_path)
        
        print("\n" + "=" * 60)
        print("Hybrid Model Training Complete!")
        print(f"Model saved to: {model_path}")
        print("=" * 60)
        
        return True
    except Exception as e:
        print(f"Error training Hybrid model: {e}")
        return False

def main():
    print("\n" + "=" * 60)
    print("Image Denoising Model Training Script")
    print("=" * 60)
    
    # Check for dataset directories
    noisy_dir = 'dataset/noisy'
    clean_dir = 'dataset/original_png'
    
    if len(sys.argv) > 2:
        noisy_dir = sys.argv[1]
        clean_dir = sys.argv[2]
    
    print(f"\nDataset Configuration:")
    print(f"Noisy images: {noisy_dir}")
    print(f"Clean images: {clean_dir}")
    
    if not os.path.exists(noisy_dir):
        print(f"\nError: Noisy directory not found: {noisy_dir}")
        print("Please create the directory and add noisy images, or specify the correct path.")
        print("Usage: python train_models.py <noisy_dir> <clean_dir>")
        return
    
    if not os.path.exists(clean_dir):
        print(f"\nError: Clean directory not found: {clean_dir}")
        print("Please create the directory and add clean images, or specify the correct path.")
        print("Usage: python train_models.py <noisy_dir> <clean_dir>")
        return
    
    # Count images
    noisy_count = len([f for f in os.listdir(noisy_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    clean_count = len([f for f in os.listdir(clean_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"Found {noisy_count} noisy images and {clean_count} clean images")
    
    if noisy_count == 0 or clean_count == 0:
        print("\nError: No images found in dataset directories!")
        return
    
    print("\nSelect models to train:")
    print("1. Deep Learning Model (U-Net)")
    print("2. Hybrid Model (FFT + Deep Learning)")
    print("3. Both models")
    
    choice = input("\nEnter your choice (1/2/3) [default: 3]: ").strip() or "3"
    
    epochs_dl = 50
    epochs_hybrid = 30
    
    if choice in ['1', '3']:
        print("\n" + "=" * 60)
        epochs_input = input(f"Enter number of epochs for Deep Learning model [default: {epochs_dl}]: ").strip()
        if epochs_input:
            epochs_dl = int(epochs_input)
        
        success = train_deep_learning_model(noisy_dir, clean_dir, epochs_dl)
        if not success:
            print("Deep Learning model training failed!")
    
    if choice in ['2', '3']:
        print("\n" + "=" * 60)
        epochs_input = input(f"Enter number of epochs for Hybrid model [default: {epochs_hybrid}]: ").strip()
        if epochs_input:
            epochs_hybrid = int(epochs_input)
        
        success = train_hybrid_model(noisy_dir, clean_dir, epochs_hybrid)
        if not success:
            print("Hybrid model training failed!")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("You can now run the web application: python app.py")
    print("=" * 60)

if __name__ == "__main__":
    main()
