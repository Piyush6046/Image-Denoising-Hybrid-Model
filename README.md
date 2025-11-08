# Image Denoising System
## FFT, Deep Learning & Hybrid Approaches

A comprehensive image denoising system implementing three different approaches:
1. **FFT-based Denoising** - Frequency domain filtering using Fast Fourier Transform
2. **Deep Learning** - U-Net architecture for learned denoising
3. **Hybrid Model** - Combines FFT preprocessing with Deep Learning refinement

## Features

- ✨ **Three Denoising Methods**: FFT, Deep Learning (U-Net), and Hybrid
- 📊 **Detailed Analytics**: PSNR, MSE metrics and performance comparison
- 🔍 **Intermediate Results**: Visualize processing steps for each method
- 🎨 **Modern Web Interface**: Beautiful, responsive UI built with TailwindCSS
- 📈 **Training Visualization**: Real-time training progress and loss curves
- 🔄 **Model Comparison**: Compare all three methods side-by-side
- 💾 **Model Persistence**: Save and load trained models

## Project Structure

```
project/
├── models/
│   ├── __init__.py
│   ├── fft_denoiser.py          # FFT-based denoising
│   ├── deep_learning_denoiser.py # U-Net model
│   └── hybrid_denoiser.py        # Hybrid approach
├── templates/
│   ├── index.html                # Main denoising interface
│   └── train.html                # Model training interface
├── dataset/
│   ├── noisy/                    # Noisy training images
│   └── original_png/             # Clean training images
├── trained_models/               # Saved model weights
├── uploads/                      # Temporary upload storage
├── app.py                        # Flask web application
├── train_models.py               # Training script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or download this project**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Prepare your dataset**:
   - Create `dataset/noisy` folder and add noisy images
   - Create `dataset/original_png` folder and add corresponding clean images
   - Ensure matching filenames between noisy and clean images

## Usage

### Option 1: Using Pre-trained Models (Quick Start)

If you have pre-trained models in `trained_models/` folder:

```bash
python app.py
```

Then open your browser to `http://localhost:5000`

### Option 2: Train Your Own Models

1. **Prepare your dataset** (as described above)

2. **Train models using the training script**:
```bash
python train_models.py
```

Or specify custom dataset paths:
```bash
python train_models.py path/to/noisy path/to/clean
```

3. **Or train via web interface**:
```bash
python app.py
```
Navigate to the "Train Models" page and configure training parameters.

4. **Start denoising** once training is complete!

## Dataset Requirements

### Google Drive Dataset
You can use the provided Google Drive dataset:
- Link: https://drive.google.com/drive/folders/16m2Rskx1yZ92DcEwC9AuA63GF4SD3c6R?usp=sharing
- Download and extract to `dataset/` folder
- Structure should be:
  - `dataset/noisy/` - Contains noisy images
  - `dataset/original_png/` - Contains clean images

### Custom Dataset
- **Format**: PNG, JPG, or JPEG
- **Structure**: Two folders with matching filenames
- **Size**: At least 50-100 image pairs recommended
- **Resolution**: Any resolution (will be resized to 256x256 for training)

## Model Details

### 1. FFT Denoiser
- **Method**: Frequency domain filtering with Butterworth low-pass filter
- **Advantages**:
  - No training required
  - Fast processing
  - Good for high-frequency noise
- **Use Case**: Quick denoising without training data

### 2. Deep Learning Denoiser
- **Architecture**: U-Net with encoder-decoder structure
- **Layers**:
  - Encoder: 3 conv blocks with max pooling
  - Bottleneck: 512 filters
  - Decoder: 3 upsampling blocks with skip connections
- **Training**: Requires noisy-clean image pairs
- **Advantages**:
  - Learns complex noise patterns
  - Better for structured noise
- **Use Case**: When you have training data and need best quality

### 3. Hybrid Denoiser
- **Method**: FFT preprocessing + Deep Learning refinement
- **Pipeline**:
  1. FFT removes high-frequency noise
  2. Lighter U-Net refines the result
  3. Weighted combination of both outputs
- **Advantages**:
  - Combines strengths of both methods
  - More robust to different noise types
  - Faster training than pure DL
- **Use Case**: Best overall performance

## Web Interface

### Main Page (Denoising)
- Upload noisy images
- Select denoising method (FFT/DL/Hybrid)
- View results with metrics (PSNR, MSE)
- See intermediate processing steps
- Compare all three methods side-by-side

### Training Page
- Configure training parameters
- Monitor training progress
- View loss curves and metrics
- Automatic model saving

## Metrics Explained

- **PSNR (Peak Signal-to-Noise Ratio)**: Higher is better (typically 20-40 dB)
  - Measures quality of denoised image
  - >30 dB is considered good quality

- **MSE (Mean Squared Error)**: Lower is better
  - Average squared difference between images
  - Closer to 0 means better denoising

- **Processing Time**: Time taken to denoise the image

## API Endpoints

- `GET /` - Main denoising interface
- `GET /train` - Training interface
- `POST /api/denoise` - Denoise an image
- `POST /api/train` - Train a model
- `GET /api/model_status` - Check model availability
- `POST /api/compare` - Compare all models

## Troubleshooting

### "Model not trained" error
- Train the model first using the training page or `train_models.py` script
- Or use FFT method which doesn't require training

### "Directory not found" error
- Ensure `dataset/noisy` and `dataset/original_png` folders exist
- Add images to both folders

### Out of memory during training
- Reduce batch size in training configuration
- Reduce number of training images
- Use smaller image sizes

### Slow training
- Training 100 images for 30 epochs takes 10-30 minutes on CPU
- Use GPU for faster training (TensorFlow will auto-detect)
- Reduce epochs or number of images

## Performance Tips

1. **For best quality**: Use Hybrid model with trained weights
2. **For speed**: Use FFT method (no training needed)
3. **For learning**: Train Deep Learning model with more epochs (50+)
4. **For comparison**: Use the "Compare All Models" feature

## Technical Details

### FFT Implementation
- Applies 2D FFT to each color channel
- Uses Butterworth low-pass filter (order 3-4)
- Cutoff frequency at 30-35% of maximum
- Inverse FFT to reconstruct image

### U-Net Architecture
- Input: 256x256x3 RGB images
- Encoder: 64→128→256→512 filters
- Decoder: 512→256→128→64 filters
- Skip connections preserve spatial information
- Output: 256x256x3 denoised image

### Hybrid Approach
- Stage 1: FFT denoising (removes high-freq noise)
- Stage 2: Lighter U-Net (32→64→128 filters)
- Stage 3: Weighted blend (40% FFT + 60% DL)

## Future Enhancements

- [ ] Add more noise types (Gaussian, Salt & Pepper, Speckle)
- [ ] Implement GAN-based denoising
- [ ] Add batch processing for multiple images
- [ ] Export denoised images in bulk
- [ ] Add more metrics (SSIM, etc.)
- [ ] Mobile-responsive improvements

## Credits

Developed for image denoising research and education.

## License

MIT License - Feel free to use for your projects!

## Support

For issues or questions:
1. Check the Troubleshooting section
2. Ensure all dependencies are installed
3. Verify dataset structure is correct

---

