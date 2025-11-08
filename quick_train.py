"""
Quick training script with optimal settings for best results
"""

import os
import sys
from models.deep_learning_denoiser import DeepLearningDenoiser
from models.hybrid_denoiser import HybridDenoiser

def main():
    print("=" * 60)
    print("QUICK MODEL TRAINING")
    print("=" * 60)
    
    # Check if dataset exists
    noisy_dir = "dataset/noisy"
    clean_dir = "dataset/original_png"
    
    if not os.path.exists(noisy_dir) or not os.path.exists(clean_dir):
        print("\n❌ Dataset not found!")
        print("\nPlease do ONE of the following:")
        print("1. Download your Google Drive dataset and place in dataset/ folder")
        print("2. Run: python create_sample_dataset.py")
        print("\nSee GOOGLE_DRIVE_SETUP.md for detailed instructions.")
        return
    
    # Count images
    noisy_count = len([f for f in os.listdir(noisy_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    clean_count = len([f for f in os.listdir(clean_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"\n✓ Found {noisy_count} noisy images")
    print(f"✓ Found {clean_count} clean images")
    
    if noisy_count == 0 or clean_count == 0:
        print("\n❌ No images found in dataset folders!")
        return
    
    # Determine epochs based on dataset size
    if noisy_count < 30:
        epochs = 20
        print(f"\n⚠ Small dataset detected. Using {epochs} epochs.")
    elif noisy_count < 100:
        epochs = 30
        print(f"\n✓ Medium dataset. Using {epochs} epochs.")
    else:
        epochs = 40
        print(f"\n✓ Large dataset. Using {epochs} epochs for best results.")
    
    print("\n" + "=" * 60)
    print("TRAINING DEEP LEARNING MODEL")
    print("=" * 60)
    
    try:
        dl_denoiser = DeepLearningDenoiser()
        print("\n📚 Training Deep Learning model...")
        print(f"   - Architecture: Residual U-Net with Channel Attention")
        print(f"   - Epochs: {epochs}")
        print(f"   - Batch size: 8")
        print(f"   - Learning rate: 0.0001")
        print(f"   - Estimated time: {epochs // 2}-{epochs} minutes\n")
        
        history = dl_denoiser.train(noisy_dir, clean_dir, epochs=epochs, batch_size=8)
        
        # Save model
        os.makedirs('trained_models', exist_ok=True)
        dl_denoiser.save_model('trained_models/dl_model.h5')
        
        print("\n✅ Deep Learning model trained and saved!")
        print(f"   Final loss: {history['loss'][-1]:.4f}")
        print(f"   Final val_loss: {history['val_loss'][-1]:.4f}")
        
    except Exception as e:
        print(f"\n❌ Error training DL model: {e}")
        print("   Continuing with Hybrid model...")
    
    print("\n" + "=" * 60)
    print("TRAINING HYBRID MODEL")
    print("=" * 60)
    
    try:
        hybrid_denoiser = HybridDenoiser()
        print("\n📚 Training Hybrid model...")
        print(f"   - Architecture: FFT + Lighter U-Net")
        print(f"   - Epochs: {epochs}")
        print(f"   - Batch size: 8")
        print(f"   - Estimated time: {epochs // 3}-{epochs // 2} minutes\n")
        
        history = hybrid_denoiser.train(noisy_dir, clean_dir, epochs=epochs, batch_size=8)
        
        # Save model
        hybrid_denoiser.save_model('trained_models/hybrid_model.h5')
        
        print("\n✅ Hybrid model trained and saved!")
        print(f"   Final loss: {history['loss'][-1]:.4f}")
        print(f"   Final val_loss: {history['val_loss'][-1]:.4f}")
        
    except Exception as e:
        print(f"\n❌ Error training Hybrid model: {e}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print("\n✅ Models saved to: trained_models/")
    print("   - trained_models/dl_model.h5")
    print("   - trained_models/hybrid_model.h5")
    print("\n🚀 Next steps:")
    print("   1. Run: python app.py")
    print("   2. Go to: http://localhost:5000")
    print("   3. Upload an image and test all models!")
    print("\n💡 Tip: FFT model works without training!")
    print("=" * 60)

if __name__ == "__main__":
    main()
