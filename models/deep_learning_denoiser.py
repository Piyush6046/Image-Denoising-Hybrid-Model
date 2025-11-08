import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import cv2
import os
import json
from datetime import datetime
from .pridnet_layers import ConvolutionalBlock, ChannelAttention, ResidualBlock

class DeepLearningDenoiser:
    """Deep Learning based image denoising using U-Net architecture"""
    
    def __init__(self, model_path=None):
        self.model = None
        self.model_path = model_path
        self.training_history = {}
        self.intermediate_results = {}
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            self.model = self.build_model()
    
    def build_model(self, input_shape=(256, 256, 3)):
        """Build improved U-Net architecture with residual blocks and attention"""
        inputs = keras.Input(shape=input_shape)
        
        # Initial convolution
        x = layers.Conv2D(64, 3, padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        # Encoder with residual blocks
        # Level 1
        conv1 = ResidualBlock(64)(x)
        conv1 = ResidualBlock(64)(conv1)
        pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)
        
        # Level 2
        conv2 = layers.Conv2D(128, 3, padding='same')(pool1)
        conv2 = layers.BatchNormalization()(conv2)
        conv2 = layers.Activation('relu')(conv2)
        conv2 = ResidualBlock(128)(conv2)
        pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)
        
        # Level 3
        conv3 = layers.Conv2D(256, 3, padding='same')(pool2)
        conv3 = layers.BatchNormalization()(conv3)
        conv3 = layers.Activation('relu')(conv3)
        conv3 = ResidualBlock(256)(conv3)
        pool3 = layers.MaxPooling2D(pool_size=(2, 2))(conv3)
        
        # Bottleneck with attention
        conv4 = layers.Conv2D(512, 3, padding='same')(pool3)
        conv4 = layers.BatchNormalization()(conv4)
        conv4 = layers.Activation('relu')(conv4)
        conv4 = ResidualBlock(512)(conv4)
        conv4 = ChannelAttention(C=512)(conv4)
        
        # Decoder with skip connections
        # Level 3
        up5 = layers.UpSampling2D(size=(2, 2))(conv4)
        up5 = layers.concatenate([up5, conv3])
        conv5 = layers.Conv2D(256, 3, padding='same')(up5)
        conv5 = layers.BatchNormalization()(conv5)
        conv5 = layers.Activation('relu')(conv5)
        conv5 = ResidualBlock(256)(conv5)
        
        # Level 2
        up6 = layers.UpSampling2D(size=(2, 2))(conv5)
        up6 = layers.concatenate([up6, conv2])
        conv6 = layers.Conv2D(128, 3, padding='same')(up6)
        conv6 = layers.BatchNormalization()(conv6)
        conv6 = layers.Activation('relu')(conv6)
        conv6 = ResidualBlock(128)(conv6)
        
        # Level 1
        up7 = layers.UpSampling2D(size=(2, 2))(conv6)
        up7 = layers.concatenate([up7, conv1])
        conv7 = layers.Conv2D(64, 3, padding='same')(up7)
        conv7 = layers.BatchNormalization()(conv7)
        conv7 = layers.Activation('relu')(conv7)
        conv7 = ResidualBlock(64)(conv7)
        
        # Output layer
        outputs = layers.Conv2D(3, 1, activation='sigmoid')(conv7)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), 
                     loss='mse', 
                     metrics=['mae', 'mse'])
        
        return model
    
    def preprocess_image(self, image, target_size=(256, 256)):
        """Preprocess image for model input"""
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Resize
        resized = cv2.resize(image, target_size)
        # Normalize to 0-1
        normalized = resized.astype(np.float32) / 255.0
        return normalized
    
    def postprocess_image(self, image, original_shape):
        """Postprocess model output"""
        # Denormalize
        image = (image * 255.0).astype(np.uint8)
        # Resize to original shape
        if image.shape[:2] != original_shape[:2]:
            image = cv2.resize(image, (original_shape[1], original_shape[0]))
        return image
    
    def train(self, noisy_dir, clean_dir, epochs=50, batch_size=8, validation_split=0.2):
        """
        Train the model on noisy and clean image pairs
        Args:
            noisy_dir: directory containing noisy images
            clean_dir: directory containing clean images
            epochs: number of training epochs
            batch_size: batch size for training
        """
        print("Loading training data...")
        
        # Load images
        noisy_images = []
        clean_images = []
        
        noisy_files = sorted([f for f in os.listdir(noisy_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        clean_files = sorted([f for f in os.listdir(clean_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        print(f"Found {len(noisy_files)} noisy images and {len(clean_files)} clean images")
        
        for noisy_file, clean_file in zip(noisy_files[:100], clean_files[:100]):  # Limit for faster training
            noisy_path = os.path.join(noisy_dir, noisy_file)
            clean_path = os.path.join(clean_dir, clean_file)
            
            noisy_img = cv2.imread(noisy_path)
            clean_img = cv2.imread(clean_path)
            
            if noisy_img is not None and clean_img is not None:
                noisy_img = cv2.cvtColor(noisy_img, cv2.COLOR_BGR2RGB)
                clean_img = cv2.cvtColor(clean_img, cv2.COLOR_BGR2RGB)
                
                noisy_processed = self.preprocess_image(noisy_img)
                clean_processed = self.preprocess_image(clean_img)
                
                noisy_images.append(noisy_processed)
                clean_images.append(clean_processed)
        
        X_train = np.array(noisy_images)
        y_train = np.array(clean_images)
        
        print(f"Training data shape: {X_train.shape}")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5)
        ]
        
        # Train
        print("Starting training...")
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        self.training_history = {
            'loss': [float(x) for x in history.history['loss']],
            'val_loss': [float(x) for x in history.history['val_loss']],
            'mae': [float(x) for x in history.history['mae']],
            'val_mae': [float(x) for x in history.history['val_mae']],
            'epochs': len(history.history['loss'])
        }
        
        print("Training completed!")
        return self.training_history
    
    def denoise(self, image):
        """Denoise image using trained model"""
        if self.model is None:
            print("Warning: Model not trained. Returning original image.")
            return image.copy()
        
        try:
            original_shape = image.shape
            self.intermediate_results['original'] = image.copy()
            
            # Preprocess
            preprocessed = self.preprocess_image(image)
            self.intermediate_results['preprocessed'] = (preprocessed * 255).astype(np.uint8)
            
            # Predict
            input_batch = np.expand_dims(preprocessed, axis=0)
            prediction = self.model.predict(input_batch, verbose=0)[0]
            
            # Clip prediction to valid range [0, 1]
            prediction = np.clip(prediction, 0, 1)
            
            # Postprocess
            denoised = self.postprocess_image(prediction, original_shape)
            self.intermediate_results['denoised'] = denoised
            
            return denoised
        except Exception as e:
            print(f"Error during denoising: {e}")
            return image.copy()
    
    def save_model(self, path):
        """Save model to disk"""
        self.model.save(path)
        
        # Save training history
        history_path = path.replace('.h5', '_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f)
        
        print(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load model from disk"""
        self.model = keras.models.load_model(path)
        
        # Load training history if exists
        history_path = path.replace('.h5', '_history.json')
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                self.training_history = json.load(f)
        
        print(f"Model loaded from {path}")
    
    def get_intermediate_results(self):
        """Return intermediate processing results"""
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
