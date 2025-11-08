from flask import Flask, render_template, request, jsonify, send_file
import os
import cv2
import numpy as np
import tensorflow as tf
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image
import json
from datetime import datetime

from models.fft_denoiser import FFTDenoiser
from models.deep_learning_denoiser import DeepLearningDenoiser
from models.hybrid_denoiser import HybridDenoiser
from models.pridnet_layers import ConvolutionalBlock, ChannelAttention, ResidualBlock

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['MODELS_FOLDER'] = 'trained_models'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODELS_FOLDER'], exist_ok=True)
os.makedirs('static/results', exist_ok=True)

# Initialize denoisers
fft_denoiser = FFTDenoiser()
dl_denoiser = DeepLearningDenoiser()
hybrid_denoiser = HybridDenoiser()

# Try to load pre-trained models
dl_model_path = os.path.join(app.config['MODELS_FOLDER'], 'dl_model.h5')
hybrid_model_path = os.path.join(app.config['MODELS_FOLDER'], 'hybrid_model.h5')

# Custom objects for loading models with custom layers
custom_objects = {
    'ConvolutionalBlock': ConvolutionalBlock,
    'ChannelAttention': ChannelAttention,
    'ResidualBlock': ResidualBlock
}

if os.path.exists(dl_model_path):
    try:
        dl_denoiser.model = tf.keras.models.load_model(dl_model_path, custom_objects=custom_objects)
        print("Loaded pre-trained DL model")
    except Exception as e:
        print(f"Could not load DL model: {e}")

if os.path.exists(hybrid_model_path):
    try:
        hybrid_denoiser.dl_model = tf.keras.models.load_model(hybrid_model_path, custom_objects=custom_objects)
        print("Loaded pre-trained Hybrid model")
    except Exception as e:
        print(f"Could not load Hybrid model: {e}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'bmp'}

def image_to_base64(image):
    """Convert numpy array to base64 string"""
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Convert BGR to RGB if needed
    if image.shape[2] == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image
    
    pil_img = Image.fromarray(image_rgb)
    buffered = BytesIO()
    pil_img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train')
def train_page():
    return render_template('train.html')

@app.route('/api/denoise', methods=['POST'])
def denoise_image():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        model_type = request.form.get('model', 'fft')
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Read image
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Store original for metrics
        original_image = image.copy()
        
        # Denoise based on model type
        start_time = datetime.now()
        
        if model_type == 'fft':
            denoised = fft_denoiser.denoise(image)
            intermediate = fft_denoiser.get_intermediate_results()
            metrics = fft_denoiser.calculate_metrics(original_image, image, denoised)
        elif model_type == 'deep_learning':
            if dl_denoiser.model is None:
                return jsonify({'error': 'Deep Learning model not trained. Please train the model first.'}), 400
            denoised = dl_denoiser.denoise(image)
            intermediate = dl_denoiser.get_intermediate_results()
            metrics = dl_denoiser.calculate_metrics(original_image, image, denoised)
        elif model_type == 'hybrid':
            if hybrid_denoiser.dl_model is None:
                return jsonify({'error': 'Hybrid model not trained. Please train the model first.'}), 400
            denoised = hybrid_denoiser.denoise(image)
            intermediate = hybrid_denoiser.get_intermediate_results()
            metrics = hybrid_denoiser.calculate_metrics(original_image, image, denoised)
        else:
            return jsonify({'error': 'Invalid model type'}), 400
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Prepare response
        response = {
            'original': image_to_base64(image),
            'denoised': image_to_base64(denoised),
            'metrics': metrics,
            'processing_time': processing_time,
            'intermediate_results': {}
        }
        
        # Add intermediate results
        for key, value in intermediate.items():
            if isinstance(value, np.ndarray):
                response['intermediate_results'][key] = image_to_base64(value)
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/train', methods=['POST'])
def train_model():
    try:
        model_type = request.form.get('model', 'deep_learning')
        noisy_dir = request.form.get('noisy_dir', 'dataset/noisy')
        clean_dir = request.form.get('clean_dir', 'dataset/original_png')
        epochs = int(request.form.get('epochs', 30))
        
        # Check if directories exist
        if not os.path.exists(noisy_dir):
            return jsonify({'error': f'Noisy directory not found: {noisy_dir}'}), 400
        if not os.path.exists(clean_dir):
            return jsonify({'error': f'Clean directory not found: {clean_dir}'}), 400
        
        # Train based on model type
        if model_type == 'deep_learning':
            history = dl_denoiser.train(noisy_dir, clean_dir, epochs=epochs)
            dl_denoiser.save_model(dl_model_path)
            return jsonify({
                'message': 'Deep Learning model trained successfully',
                'history': history
            })
        elif model_type == 'hybrid':
            history = hybrid_denoiser.train(noisy_dir, clean_dir, epochs=epochs)
            hybrid_denoiser.save_model(hybrid_model_path)
            return jsonify({
                'message': 'Hybrid model trained successfully',
                'history': history
            })
        else:
            return jsonify({'error': 'FFT model does not require training'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model_status', methods=['GET'])
def model_status():
    """Check which models are available"""
    return jsonify({
        'fft': True,  # Always available
        'deep_learning': dl_denoiser.model is not None,
        'hybrid': hybrid_denoiser.dl_model is not None,
        'dl_model_exists': os.path.exists(dl_model_path),
        'hybrid_model_exists': os.path.exists(hybrid_model_path)
    })

@app.route('/api/compare', methods=['POST'])
def compare_models():
    """Compare all three models on the same image"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read image
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        results = {
            'original': image_to_base64(image),
            'models': {}
        }
        
        # FFT
        fft_denoised = fft_denoiser.denoise(image.copy())
        fft_metrics = fft_denoiser.calculate_metrics(image, image, fft_denoised)
        results['models']['fft'] = {
            'denoised': image_to_base64(fft_denoised),
            'metrics': fft_metrics
        }
        
        # Deep Learning
        if dl_denoiser.model is not None:
            dl_denoised = dl_denoiser.denoise(image.copy())
            dl_metrics = dl_denoiser.calculate_metrics(image, image, dl_denoised)
            results['models']['deep_learning'] = {
                'denoised': image_to_base64(dl_denoised),
                'metrics': dl_metrics
            }
        
        # Hybrid
        if hybrid_denoiser.dl_model is not None:
            hybrid_denoised = hybrid_denoiser.denoise(image.copy())
            hybrid_metrics = hybrid_denoiser.calculate_metrics(image, image, hybrid_denoised)
            results['models']['hybrid'] = {
                'denoised': image_to_base64(hybrid_denoised),
                'metrics': hybrid_metrics
            }
        
        return jsonify(results)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Image Denoising Application...")
    print("FFT Model: Ready")
    print(f"Deep Learning Model: {'Ready' if dl_denoiser.model else 'Not Trained'}")
    print(f"Hybrid Model: {'Ready' if hybrid_denoiser.dl_model else 'Not Trained'}")
    app.run(debug=True, host='0.0.0.0', port=5000)
