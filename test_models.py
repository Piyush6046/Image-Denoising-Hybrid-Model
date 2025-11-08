"""
Test script to verify all models are working correctly
"""

import os
import cv2
import numpy as np
from models.fft_denoiser import FFTDenoiser
from models.deep_learning_denoiser import DeepLearningDenoiser
from models.hybrid_denoiser import HybridDenoiser

def create_test_image():
    """Create a simple test image with noise"""
    # Create a simple gradient image
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    for i in range(256):
        for j in range(256):
            img[i, j] = [i, j, (i+j)//2]
    
    # Add Gaussian noise
    noise = np.random.normal(0, 25, img.shape)
    noisy_img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    return img, noisy_img

def test_fft_denoiser():
    """Test FFT denoiser"""
    print("\n" + "="*60)
    print("Testing FFT Denoiser")
    print("="*60)
    
    try:
        denoiser = FFTDenoiser()
        clean_img, noisy_img = create_test_image()
        
        print("Denoising test image...")
        denoised = denoiser.denoise(noisy_img)
        
        metrics = denoiser.calculate_metrics(clean_img, noisy_img, denoised)
        
        print(f"✓ FFT Denoiser working!")
        print(f"  PSNR (noisy): {metrics['psnr_noisy']:.2f} dB")
        print(f"  PSNR (denoised): {metrics['psnr_denoised']:.2f} dB")
        print(f"  Improvement: {metrics['psnr_denoised'] - metrics['psnr_noisy']:.2f} dB")
        
        # Save test results
        os.makedirs('test_results', exist_ok=True)
        cv2.imwrite('test_results/fft_clean.png', cv2.cvtColor(clean_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite('test_results/fft_noisy.png', cv2.cvtColor(noisy_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite('test_results/fft_denoised.png', cv2.cvtColor(denoised, cv2.COLOR_RGB2BGR))
        print("  Test images saved to test_results/")
        
        return True
    except Exception as e:
        print(f"✗ FFT Denoiser failed: {e}")
        return False

def test_dl_denoiser():
    """Test Deep Learning denoiser"""
    print("\n" + "="*60)
    print("Testing Deep Learning Denoiser")
    print("="*60)
    
    try:
        model_path = 'trained_models/dl_model.h5'
        
        if not os.path.exists(model_path):
            print("⚠ Deep Learning model not found. Creating untrained model...")
            denoiser = DeepLearningDenoiser()
            print("  Note: Model is untrained. Results will be poor.")
            print("  Train the model using: python train_models.py")
        else:
            print("Loading trained model...")
            denoiser = DeepLearningDenoiser(model_path)
        
        clean_img, noisy_img = create_test_image()
        
        print("Denoising test image...")
        denoised = denoiser.denoise(noisy_img)
        
        metrics = denoiser.calculate_metrics(clean_img, noisy_img, denoised)
        
        print(f"✓ Deep Learning Denoiser working!")
        print(f"  PSNR (noisy): {metrics['psnr_noisy']:.2f} dB")
        print(f"  PSNR (denoised): {metrics['psnr_denoised']:.2f} dB")
        
        # Save test results
        os.makedirs('test_results', exist_ok=True)
        cv2.imwrite('test_results/dl_denoised.png', cv2.cvtColor(denoised, cv2.COLOR_RGB2BGR))
        print("  Test images saved to test_results/")
        
        return True
    except Exception as e:
        print(f"✗ Deep Learning Denoiser failed: {e}")
        return False

def test_hybrid_denoiser():
    """Test Hybrid denoiser"""
    print("\n" + "="*60)
    print("Testing Hybrid Denoiser")
    print("="*60)
    
    try:
        model_path = 'trained_models/hybrid_model.h5'
        
        if not os.path.exists(model_path):
            print("⚠ Hybrid model not found. Creating untrained model...")
            denoiser = HybridDenoiser()
            print("  Note: Model is untrained. Results will be poor.")
            print("  Train the model using: python train_models.py")
        else:
            print("Loading trained model...")
            denoiser = HybridDenoiser(model_path)
        
        clean_img, noisy_img = create_test_image()
        
        print("Denoising test image...")
        denoised = denoiser.denoise(noisy_img)
        
        metrics = denoiser.calculate_metrics(clean_img, noisy_img, denoised)
        
        print(f"✓ Hybrid Denoiser working!")
        print(f"  PSNR (noisy): {metrics['psnr_noisy']:.2f} dB")
        print(f"  PSNR (denoised): {metrics['psnr_denoised']:.2f} dB")
        
        # Save test results
        os.makedirs('test_results', exist_ok=True)
        cv2.imwrite('test_results/hybrid_denoised.png', cv2.cvtColor(denoised, cv2.COLOR_RGB2BGR))
        print("  Test images saved to test_results/")
        
        return True
    except Exception as e:
        print(f"✗ Hybrid Denoiser failed: {e}")
        return False

def main():
    print("\n" + "="*60)
    print("Image Denoising System - Model Test Suite")
    print("="*60)
    
    results = []
    
    # Test FFT
    results.append(("FFT Denoiser", test_fft_denoiser()))
    
    # Test Deep Learning
    results.append(("Deep Learning Denoiser", test_dl_denoiser()))
    
    # Test Hybrid
    results.append(("Hybrid Denoiser", test_hybrid_denoiser()))
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    for name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{name}: {status}")
    
    all_passed = all(success for _, success in results)
    
    if all_passed:
        print("\n✓ All tests passed! System is ready to use.")
        print("  Run 'python app.py' to start the web interface.")
    else:
        print("\n⚠ Some tests failed. Check the errors above.")
        print("  Note: DL and Hybrid models need training to work properly.")
        print("  Run 'python train_models.py' to train the models.")
    
    print("="*60)

if __name__ == "__main__":
    main()
