import numpy as np
import cv2
from scipy import fftpack
import tensorflow as tf
from tensorflow import keras
import os
from .pridnet_layers import ResidualBlock, ChannelAttention

class HybridDenoiser:
    """Hybrid denoising combining FFT and Deep Learning"""
    
    def __init__(self, dl_model_path=None):
        self.dl_model = None
        self.intermediate_results = {}
        
        if dl_model_path and os.path.exists(dl_model_path):
            self.dl_model = keras.models.load_model(dl_model_path)
        else:
            self.dl_model = self.build_model()
    
    def build_model(self, input_shape=(256, 256, 3)):
        """Build a lighter U-Net for hybrid approach"""
        inputs = keras.Input(shape=input_shape)
        
        # Encoder
        conv1 = keras.layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
        conv1 = keras.layers.Conv2D(32, 3, activation='relu', padding='same')(conv1)
        pool1 = keras.layers.MaxPooling2D(pool_size=(2, 2))(conv1)
        
        conv2 = keras.layers.Conv2D(64, 3, activation='relu', padding='same')(pool1)
        conv2 = keras.layers.Conv2D(64, 3, activation='relu', padding='same')(conv2)
        pool2 = keras.layers.MaxPooling2D(pool_size=(2, 2))(conv2)
        
        # Bottleneck
        conv3 = keras.layers.Conv2D(128, 3, activation='relu', padding='same')(pool2)
        conv3 = keras.layers.Conv2D(128, 3, activation='relu', padding='same')(conv3)
        
        # Decoder
        up4 = keras.layers.UpSampling2D(size=(2, 2))(conv3)
        up4 = keras.layers.concatenate([up4, conv2])
        conv4 = keras.layers.Conv2D(64, 3, activation='relu', padding='same')(up4)
        conv4 = keras.layers.Conv2D(64, 3, activation='relu', padding='same')(conv4)
        
        up5 = keras.layers.UpSampling2D(size=(2, 2))(conv4)
        up5 = keras.layers.concatenate([up5, conv1])
        conv5 = keras.layers.Conv2D(32, 3, activation='relu', padding='same')(up5)
        conv5 = keras.layers.Conv2D(32, 3, activation='relu', padding='same')(conv5)
        
        outputs = keras.layers.Conv2D(3, 1, activation='sigmoid')(conv5)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return model
    
    def fft_denoise_stage(self, image, threshold_percentile=92):
        """First stage: Improved FFT-based denoising"""
        # Convert to float
        img_float = image.astype(np.float64)
        
        # Process each channel
        denoised_channels = []
        fft_masks = []
        
        for c in range(image.shape[2] if len(image.shape) == 3 else 1):
            if len(image.shape) == 3:
                channel = img_float[:, :, c]
            else:
                channel = img_float
            
            M, N = channel.shape
            
            # Apply FFT
            F = fftpack.fftn(channel)
            F_magnitude = np.abs(F)
            
            # Shift zero frequency component to center
            F_magnitude_shifted = fftpack.fftshift(F_magnitude)
            
            # Set block around center to zero (remove DC component area)
            K = 30
            F_magnitude_shifted[M // 2 - K: M // 2 + K, N // 2 - K: N // 2 + K] = 0
            
            # Find peaks lower than the percentile threshold
            peaks = F_magnitude_shifted < np.percentile(F_magnitude_shifted, threshold_percentile)
            
            fft_masks.append(peaks.astype(np.uint8))
            
            # Shift peaks back to align with original spectrum
            peaks = fftpack.ifftshift(peaks)
            
            # Apply the mask
            F_filtered = F * peaks.astype(int)
            
            # Inverse FFT
            img_back = np.real(fftpack.ifft2(F_filtered))
            
            denoised_channels.append(img_back)
        
        # Combine channels
        if len(image.shape) == 3:
            fft_denoised = np.stack(denoised_channels, axis=2)
        else:
            fft_denoised = denoised_channels[0]
        
        fft_denoised = np.clip(fft_denoised, 0, 255).astype(np.uint8)
        
        return fft_denoised, fft_masks
    
    def dl_denoise_stage(self, image):
        """Second stage: Deep Learning refinement"""
        if self.dl_model is None:
            # Return input if model not trained
            return image.copy()
        
        try:
            original_shape = image.shape
            
            # Preprocess
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            resized = cv2.resize(image, (256, 256))
            normalized = resized.astype(np.float32) / 255.0
            
            # Predict
            input_batch = np.expand_dims(normalized, axis=0)
            prediction = self.dl_model.predict(input_batch, verbose=0)[0]
            
            # Clip to valid range
            prediction = np.clip(prediction, 0, 1)
            
            # Postprocess
            denoised = (prediction * 255.0).astype(np.uint8)
            if denoised.shape[:2] != original_shape[:2]:
                denoised = cv2.resize(denoised, (original_shape[1], original_shape[0]))
            
            return denoised
        except Exception as e:
            print(f"Error in DL stage: {e}")
            return image.copy()
    
    def denoise(self, image, fft_weight=0.4, dl_weight=0.6):
        """
        Hybrid denoising: FFT followed by DL refinement
        Args:
            image: input noisy image
            fft_weight: weight for FFT result in final blend
            dl_weight: weight for DL result in final blend
        """
        self.intermediate_results = {}
        self.intermediate_results['original'] = image.copy()
        
        # Stage 1: FFT Denoising
        fft_denoised, fft_masks = self.fft_denoise_stage(image)
        self.intermediate_results['fft_denoised'] = fft_denoised
        self.intermediate_results['fft_mask'] = fft_masks[0] if fft_masks else None
        
        # Stage 2: DL Refinement on FFT output
        dl_denoised = self.dl_denoise_stage(fft_denoised)
        self.intermediate_results['dl_refined'] = dl_denoised
        
        # Stage 3: Weighted combination
        # Blend FFT and DL results
        final_denoised = (fft_weight * fft_denoised.astype(np.float32) + 
                         dl_weight * dl_denoised.astype(np.float32))
        final_denoised = np.clip(final_denoised, 0, 255).astype(np.uint8)
        
        self.intermediate_results['final_denoised'] = final_denoised
        
        return final_denoised
    
    def train(self, noisy_dir, clean_dir, epochs=30, batch_size=8, validation_split=0.2):
        """Train the DL component of hybrid model"""
        print("Training hybrid model (DL component)...")
        
        # Load and preprocess training data
        noisy_images = []
        clean_images = []
        
        noisy_files = sorted([f for f in os.listdir(noisy_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        clean_files = sorted([f for f in os.listdir(clean_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        print(f"Found {len(noisy_files)} noisy images and {len(clean_files)} clean images")
        
        # First apply FFT to noisy images, then train DL to refine
        for noisy_file, clean_file in zip(noisy_files[:100], clean_files[:100]):
            noisy_path = os.path.join(noisy_dir, noisy_file)
            clean_path = os.path.join(clean_dir, clean_file)
            
            noisy_img = cv2.imread(noisy_path)
            clean_img = cv2.imread(clean_path)
            
            if noisy_img is not None and clean_img is not None:
                noisy_img = cv2.cvtColor(noisy_img, cv2.COLOR_BGR2RGB)
                clean_img = cv2.cvtColor(clean_img, cv2.COLOR_BGR2RGB)
                
                # Apply FFT preprocessing
                fft_processed, _ = self.fft_denoise_stage(noisy_img)
                
                # Resize and normalize
                fft_processed = cv2.resize(fft_processed, (256, 256))
                clean_img = cv2.resize(clean_img, (256, 256))
                
                fft_processed = fft_processed.astype(np.float32) / 255.0
                clean_img = clean_img.astype(np.float32) / 255.0
                
                noisy_images.append(fft_processed)
                clean_images.append(clean_img)
        
        X_train = np.array(noisy_images)
        y_train = np.array(clean_images)
        
        print(f"Training data shape: {X_train.shape}")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4)
        ]
        
        # Train
        history = self.dl_model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training completed!")
        return history.history
    
    def save_model(self, path):
        """Save the DL component"""
        self.dl_model.save(path)
        print(f"Hybrid model saved to {path}")
    
    def load_model(self, path):
        """Load the DL component"""
        self.dl_model = keras.models.load_model(path)
        print(f"Hybrid model loaded from {path}")
    
    def get_intermediate_results(self):
        """Return all intermediate results"""
        return self.intermediate_results
    
    def calculate_metrics(self, original, noisy, denoised):
        """Calculate PSNR and MSE metrics"""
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
