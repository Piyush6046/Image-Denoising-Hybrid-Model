"""Quick FFT test to verify improvements"""

import numpy as np
import cv2
from models.fft_denoiser import FFTDenoiser

print("=" * 60)
print("TESTING FFT DENOISER")
print("=" * 60)

# Create a simple test image with noise
print("\n1. Creating test image with noise...")
clean_img = np.ones((256, 256, 3), dtype=np.uint8) * 128
# Add some structure
cv2.rectangle(clean_img, (50, 50), (200, 200), (200, 200, 200), -1)
cv2.circle(clean_img, (128, 128), 40, (50, 50, 50), -1)

# Add Gaussian noise
noise = np.random.normal(0, 25, clean_img.shape)
noisy_img = np.clip(clean_img + noise, 0, 255).astype(np.uint8)

print(f"   Clean image shape: {clean_img.shape}")
print(f"   Noisy image shape: {noisy_img.shape}")

# Test FFT denoiser
print("\n2. Testing FFT Denoiser...")
try:
    denoiser = FFTDenoiser()
    denoised = denoiser.denoise(noisy_img)
    
    print(f"   ✓ Denoising successful!")
    print(f"   Denoised shape: {denoised.shape}")
    print(f"   Denoised dtype: {denoised.dtype}")
    print(f"   Denoised range: [{denoised.min()}, {denoised.max()}]")
    
    # Calculate metrics
    metrics = denoiser.calculate_metrics(clean_img, noisy_img, denoised)
    
    print(f"\n3. Metrics:")
    print(f"   PSNR (noisy):    {metrics['psnr_noisy']:.2f} dB")
    print(f"   PSNR (denoised): {metrics['psnr_denoised']:.2f} dB")
    print(f"   Improvement:     {metrics['psnr_denoised'] - metrics['psnr_noisy']:.2f} dB")
    print(f"   MSE (noisy):     {metrics['mse_noisy']:.2f}")
    print(f"   MSE (denoised):  {metrics['mse_denoised']:.2f}")
    
    # Check intermediate results
    intermediate = denoiser.get_intermediate_results()
    print(f"\n4. Intermediate results:")
    for key, value in intermediate.items():
        if value is not None:
            print(f"   ✓ {key}: {value.shape}")
        else:
            print(f"   ✗ {key}: None")
    
    # Save results
    import os
    os.makedirs('test_results', exist_ok=True)
    cv2.imwrite('test_results/fft_clean.png', cv2.cvtColor(clean_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite('test_results/fft_noisy.png', cv2.cvtColor(noisy_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite('test_results/fft_denoised.png', cv2.cvtColor(denoised, cv2.COLOR_RGB2BGR))
    
    print(f"\n5. Results saved to test_results/")
    
    # Determine if good
    if metrics['psnr_denoised'] > metrics['psnr_noisy']:
        improvement_pct = ((metrics['psnr_denoised'] - metrics['psnr_noisy']) / metrics['psnr_noisy']) * 100
        print(f"\n✅ SUCCESS! FFT improved PSNR by {improvement_pct:.1f}%")
        
        if metrics['psnr_denoised'] > 28:
            print("✅ EXCELLENT! PSNR > 28 dB (good quality)")
        elif metrics['psnr_denoised'] > 25:
            print("✓ GOOD! PSNR > 25 dB (acceptable quality)")
        else:
            print("⚠ FAIR: PSNR < 25 dB (needs improvement)")
    else:
        print(f"\n❌ FAILED: Denoised image is worse than noisy image!")
        print("   This should not happen. Check the algorithm.")
    
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
