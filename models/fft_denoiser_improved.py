import numpy as np
import cv2
from scipy import fftpack

class ImprovedFFTDenoiser:
    """Improved FFT denoiser with adaptive filtering"""
    
    def __init__(self, noise_level='auto'):
        """
        noise_level: 'low', 'medium', 'high', or 'auto'
        """
        self.noise_level = noise_level
        self.intermediate_results = {}
        
    def estimate_noise(self, image):
        """Estimate noise level in image"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Use Laplacian to estimate noise
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        noise_std = np.std(laplacian)
        
        if noise_std < 10:
            return 'low'
        elif noise_std < 25:
            return 'medium'
        else:
            return 'high'
    
    def get_filter_params(self, noise_level):
        """Get optimal filter parameters based on noise level"""
        params = {
            'low': {'cutoff': 0.35, 'order': 4},
            'medium': {'cutoff': 0.20, 'order': 5},
            'high': {'cutoff': 0.12, 'order': 6}
        }
        return params.get(noise_level, params['medium'])
    
    def denoise(self, image):
        """Denoise image using adaptive FFT filtering"""
        # Determine noise level
        if self.noise_level == 'auto':
            detected_noise = self.estimate_noise(image)
            print(f"Detected noise level: {detected_noise}")
        else:
            detected_noise = self.noise_level
        
        # Get filter parameters
        params = self.get_filter_params(detected_noise)
        
        # Process image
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
                denoised_channel = self._denoise_channel(channel, params)
                denoised_channels.append(denoised_channel)
            
            denoised_color = np.stack(denoised_channels, axis=2)
            denoised_color = np.clip(denoised_color, 0, 255).astype(np.uint8)
            self.intermediate_results['denoised'] = denoised_color
            return denoised_color
        else:
            gray = original_image.astype(np.float64)
            denoised = self._denoise_channel(gray, params)
            denoised = np.clip(denoised, 0, 255).astype(np.uint8)
            self.intermediate_results['denoised'] = denoised
            return denoised
    
    def _denoise_channel(self, channel, params):
        """Denoise single channel with given parameters"""
        M, N = channel.shape
        
        # Apply 2D FFT
        F = fftpack.fft2(channel)
        F_shifted = fftpack.fftshift(F)
        
        # Calculate magnitude spectrum
        magnitude = np.abs(F_shifted)
        magnitude_log = np.log(1 + magnitude)
        self.intermediate_results['magnitude_spectrum'] = (magnitude_log * 255 / magnitude_log.max()).astype(np.uint8)
        
        # Create Butterworth filter
        crow, ccol = M // 2, N // 2
        D0 = min(M, N) * params['cutoff']
        n = params['order']
        
        # Create filter mask
        mask = np.zeros((M, N), dtype=np.float64)
        for i in range(M):
            for j in range(N):
                D = np.sqrt((i - crow)**2 + (j - ccol)**2)
                mask[i, j] = 1 / (1 + (D / D0)**(2 * n))
        
        self.intermediate_results['frequency_mask'] = (mask * 255).astype(np.uint8)
        
        # Apply filter
        F_filtered = F_shifted * mask
        
        # Store filtered spectrum
        filtered_mag = np.abs(F_filtered)
        filtered_log = np.log(1 + filtered_mag)
        self.intermediate_results['filtered_spectrum'] = (filtered_log * 255 / filtered_log.max()).astype(np.uint8)
        
        # Inverse FFT
        F_ishifted = fftpack.ifftshift(F_filtered)
        img_back = fftpack.ifft2(F_ishifted)
        img_back = np.real(img_back)
        
        return img_back
    
    def get_intermediate_results(self):
        """Return intermediate results"""
        return self.intermediate_results
    
    def calculate_metrics(self, original, noisy, denoised):
        """Calculate PSNR and MSE"""
        mse_noisy = np.mean((original.astype(float) - noisy.astype(float)) ** 2)
        mse_denoised = np.mean((original.astype(float) - denoised.astype(float)) ** 2)
        
        if mse_denoised == 0:
            psnr_denoised = 100
        else:
            psnr_denoised = 20 * np.log10(255.0 / np.sqrt(mse_denoised))
        
        if mse_noisy == 0:
            psnr_noisy = 100
        else:
            psnr_noisy = 20 * np.log10(255.0 / np.sqrt(mse_noisy))
        
        return {
            'mse_noisy': float(mse_noisy),
            'mse_denoised': float(mse_denoised),
            'psnr_noisy': float(psnr_noisy),
            'psnr_denoised': float(psnr_denoised)
        }
