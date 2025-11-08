import numpy as np
import cv2
from scipy import fftpack
import matplotlib.pyplot as plt
from PIL import Image

class FFTDenoiser:
    """FFT-based image denoising using frequency domain filtering"""

    def __init__(self, threshold_percentile=98, use_butterworth=True):
        self.threshold_percentile = threshold_percentile
        self.use_butterworth = use_butterworth
        self.intermediate_results = {}

    def denoise(self, image):
        """
        Denoise image using FFT with Butterworth low-pass filter
        Args:
            image: numpy array (H, W, C) or (H, W)
        Returns:
            denoised_image: numpy array
        """
        # Convert to grayscale if color image
        if len(image.shape) == 3:
            is_color = True
            original_image = image.copy()
        else:
            is_color = False
            original_image = image.copy()

        # Process each channel
        if is_color:
            denoised_channels = []
            for c in range(3):
                channel = original_image[:, :, c].astype(np.float64)
                denoised_channel = self._denoise_channel(channel)
                denoised_channels.append(denoised_channel)

            denoised_color = np.stack(denoised_channels, axis=2)
            denoised_color = np.clip(denoised_color, 0, 255).astype(np.uint8)
            self.intermediate_results['denoised'] = denoised_color
            return denoised_color
        else:
            gray = original_image.astype(np.float64)
            denoised = self._denoise_channel(gray)
            denoised = np.clip(denoised, 0, 255).astype(np.uint8)
            self.intermediate_results['denoised'] = denoised
            return denoised

    def _denoise_channel(self, channel):
        """Denoise a single channel using FFT"""
        M, N = channel.shape

        # Apply 2D FFT
        F = fftpack.fft2(channel)
        F_shifted = fftpack.fftshift(F)

        # Calculate magnitude spectrum for visualization
        magnitude = np.abs(F_shifted)
        magnitude_log = np.log(1 + magnitude)
        self.intermediate_results['magnitude_spectrum'] = (magnitude_log * 255 / magnitude_log.max()).astype(np.uint8)

        # Create Butterworth low-pass filter
        crow, ccol = M // 2, N // 2

        # Calculate cutoff frequency - optimized for typical noise
        # Lower D0 = more noise removal but more blur
        # Higher D0 = less noise removal but sharper image
        D0 = min(M, N) * 0.20  # Balanced: good noise removal with acceptable sharpness
        n = 5  # Filter order: higher = sharper cutoff

        # Create filter mask
        mask = np.zeros((M, N), dtype=np.float64)
        for i in range(M):
            for j in range(N):
                D = np.sqrt((i - crow)**2 + (j - ccol)**2)
                mask[i, j] = 1 / (1 + (D / D0)**(2 * n))

        # Store mask for visualization
        self.intermediate_results['frequency_mask'] = (mask * 255).astype(np.uint8)

        # Apply filter
        F_filtered = F_shifted * mask

        # Store filtered spectrum
        filtered_mag = np.abs(F_filtered)
        filtered_log = np.log(1 + filtered_mag)
        self.intermediate_results['filtered_spectrum'] = (filtered_log * 255 / filtered_log.max()).astype(np.uint8)

        # Inverse shift and FFT
        F_ishifted = fftpack.ifftshift(F_filtered)
        img_back = fftpack.ifft2(F_ishifted)
        img_back = np.real(img_back)

        return img_back

    def get_intermediate_results(self):
        """Return intermediate processing results for visualization"""
        return self.intermediate_results

    def calculate_metrics(self, original, noisy, denoised):
        """Calculate PSNR and MSE metrics"""
        # PSNR
        mse_noisy = np.mean((original.astype(float) - noisy.astype(float)) ** 2)
        mse_denoised = np.mean((original.astype(float) - denoised.astype(float)) ** 2)

        if mse_denoised == 0:
            psnr = 100
        else:
            psnr = 20 * np.log10(255.0 / np.sqrt(mse_denoised))

        if mse_noisy == 0:
            psnr_noisy = 100
        else:
            psnr_noisy = 20 * np.log10(255.0 / np.sqrt(mse_noisy))

        return {
            'mse_noisy': float(mse_noisy),
            'mse_denoised': float(mse_denoised),
            'psnr_noisy': float(psnr_noisy),
            'psnr_denoised': float(psnr)
        }
