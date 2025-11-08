# 🏗️ System Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Web Browser (Client)                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │   Upload     │  │   Display    │  │  Training    │      │
│  │   Interface  │  │   Results    │  │  Interface   │      │
│  └──────┬───────┘  └──────▲───────┘  └──────┬───────┘      │
└─────────┼─────────────────┼─────────────────┼──────────────┘
          │                 │                 │
          │    HTTP/JSON    │                 │
          ▼                 │                 ▼
┌─────────────────────────────────────────────────────────────┐
│                   Flask Web Server (app.py)                  │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              API Endpoints                           │   │
│  │  /api/denoise  /api/train  /api/compare  /api/status│   │
│  └──────┬───────────────────┬───────────────────────────┘   │
└─────────┼───────────────────┼───────────────────────────────┘
          │                   │
          ▼                   ▼
┌─────────────────────────────────────────────────────────────┐
│                    Model Layer (models/)                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │     FFT      │  │     Deep     │  │    Hybrid    │      │
│  │   Denoiser   │  │   Learning   │  │   Denoiser   │      │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘      │
└─────────┼──────────────────┼──────────────────┼─────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────┐
│              Processing Libraries                            │
│  SciPy (FFT)   TensorFlow (DL)   OpenCV (Image Processing)  │
└─────────────────────────────────────────────────────────────┘
```

---

## Component Architecture

### 1. Frontend (HTML/JavaScript)

```
templates/
├── index.html (Main Interface)
│   ├── Upload Section
│   │   ├── File Input
│   │   ├── Model Selection (Radio Buttons)
│   │   └── Action Buttons
│   │
│   ├── Results Section
│   │   ├── Metrics Display (PSNR, MSE, Time)
│   │   ├── Image Comparison (Before/After)
│   │   └── Intermediate Results Grid
│   │
│   └── Comparison Section
│       └── Multi-Model Comparison Grid
│
└── train.html (Training Interface)
    ├── Configuration Form
    │   ├── Model Selection
    │   ├── Epochs Input
    │   └── Dataset Paths
    │
    ├── Progress Display
    │   ├── Loading Indicator
    │   └── Training Logs
    │
    └── Results Visualization
        ├── Metrics Cards
        └── Loss/MAE Charts (Chart.js)
```

### 2. Backend (Flask)

```
app.py
├── Configuration
│   ├── Upload Folder
│   ├── Models Folder
│   └── Max File Size
│
├── Model Initialization
│   ├── FFTDenoiser()
│   ├── DeepLearningDenoiser()
│   └── HybridDenoiser()
│
├── Routes
│   ├── GET  /           → index.html
│   ├── GET  /train      → train.html
│   ├── POST /api/denoise    → Denoise single image
│   ├── POST /api/train      → Train model
│   ├── GET  /api/model_status → Check model availability
│   └── POST /api/compare    → Compare all models
│
└── Helper Functions
    ├── allowed_file()
    └── image_to_base64()
```

### 3. Model Layer

```
models/
├── __init__.py
│   └── Exports: FFTDenoiser, DeepLearningDenoiser, HybridDenoiser
│
├── fft_denoiser.py
│   └── FFTDenoiser
│       ├── __init__(threshold_percentile)
│       ├── denoise(image)
│       ├── get_intermediate_results()
│       └── calculate_metrics(original, noisy, denoised)
│
├── deep_learning_denoiser.py
│   └── DeepLearningDenoiser
│       ├── __init__(model_path)
│       ├── build_model(input_shape)
│       ├── train(noisy_dir, clean_dir, epochs)
│       ├── denoise(image)
│       ├── save_model(path)
│       ├── load_model(path)
│       ├── preprocess_image(image)
│       ├── postprocess_image(image)
│       ├── get_intermediate_results()
│       └── calculate_metrics(original, noisy, denoised)
│
└── hybrid_denoiser.py
    └── HybridDenoiser
        ├── __init__(dl_model_path)
        ├── build_model(input_shape)
        ├── fft_denoise_stage(image)
        ├── dl_denoise_stage(image)
        ├── denoise(image, fft_weight, dl_weight)
        ├── train(noisy_dir, clean_dir, epochs)
        ├── save_model(path)
        ├── load_model(path)
        ├── get_intermediate_results()
        └── calculate_metrics(original, noisy, denoised)
```

---

## Data Flow

### Denoising Flow

```
1. User uploads image
   ↓
2. Browser sends POST to /api/denoise
   ↓
3. Flask receives file and model type
   ↓
4. Image decoded to numpy array
   ↓
5. Selected model processes image
   ├─→ FFT: frequency domain filtering
   ├─→ DL: U-Net prediction
   └─→ Hybrid: FFT + DL pipeline
   ↓
6. Calculate metrics (PSNR, MSE)
   ↓
7. Generate intermediate results
   ↓
8. Convert images to base64
   ↓
9. Return JSON response
   ↓
10. Browser displays results
```

### Training Flow

```
1. User configures training
   ↓
2. Browser sends POST to /api/train
   ↓
3. Flask receives configuration
   ↓
4. Load image pairs from dataset
   ├─→ Read noisy images
   └─→ Read clean images
   ↓
5. Preprocess images
   ├─→ Resize to 256×256
   ├─→ Normalize to [0, 1]
   └─→ (Hybrid: Apply FFT first)
   ↓
6. Create training batches
   ↓
7. Train model
   ├─→ Forward pass
   ├─→ Calculate loss (MSE)
   ├─→ Backward pass
   └─→ Update weights
   ↓
8. Save model and history
   ↓
9. Return training results
   ↓
10. Browser displays charts
```

---

## FFT Denoising Pipeline

```
Input Image (RGB)
    ↓
Convert to Grayscale (if needed)
    ↓
Apply 2D FFT
    fft = fftpack.fft2(gray)
    ↓
Shift zero frequency to center
    fft_shifted = fftpack.fftshift(fft)
    ↓
Calculate magnitude spectrum
    magnitude = log(|fft_shifted| + 1)
    ↓
Create Butterworth filter
    For each pixel (i, j):
        distance = √((i-center_y)² + (j-center_x)²)
        mask[i,j] = 1 / (1 + (distance/cutoff)^(2*order))
    ↓
Apply filter
    fft_filtered = fft_shifted * mask
    ↓
Inverse shift
    fft_ishifted = fftpack.ifftshift(fft_filtered)
    ↓
Inverse FFT
    img_back = fftpack.ifft2(fft_ishifted)
    ↓
Take real part and normalize
    denoised = clip(real(img_back), 0, 255)
    ↓
Apply to each RGB channel (if color)
    ↓
Output: Denoised Image
```

---

## Deep Learning Pipeline

```
Input Image (RGB, any size)
    ↓
Preprocess
    ├─→ Resize to 256×256
    └─→ Normalize to [0, 1]
    ↓
U-Net Forward Pass
    ↓
┌─────────────────────────────────────┐
│         Encoder (Downsampling)      │
│                                     │
│  Input (256×256×3)                  │
│      ↓                              │
│  Conv2D(64) + Conv2D(64)  ─────┐   │
│      ↓                         │   │
│  MaxPool(2×2)                  │   │
│      ↓                         │   │
│  Conv2D(128) + Conv2D(128) ───┼─┐ │
│      ↓                         │ │ │
│  MaxPool(2×2)                  │ │ │
│      ↓                         │ │ │
│  Conv2D(256) + Conv2D(256) ───┼─┼─┤
│      ↓                         │ │ │
│  MaxPool(2×2)                  │ │ │
│      ↓                         │ │ │
└─────────────────────────────────┼─┼─┤
                                  │ │ │
┌─────────────────────────────────┼─┼─┤
│          Bottleneck             │ │ │
│                                 │ │ │
│  Conv2D(512) + Conv2D(512)      │ │ │
│      ↓                          │ │ │
└─────────────────────────────────┼─┼─┤
                                  │ │ │
┌─────────────────────────────────┼─┼─┤
│         Decoder (Upsampling)    │ │ │
│                                 │ │ │
│  UpSample(2×2)                  │ │ │
│      ↓                          │ │ │
│  Concatenate ←──────────────────┘ │ │
│      ↓                            │ │
│  Conv2D(256) + Conv2D(256)        │ │
│      ↓                            │ │
│  UpSample(2×2)                    │ │
│      ↓                            │ │
│  Concatenate ←────────────────────┘ │
│      ↓                              │
│  Conv2D(128) + Conv2D(128)          │
│      ↓                              │
│  UpSample(2×2)                      │
│      ↓                              │
│  Concatenate ←──────────────────────┘
│      ↓                              │
│  Conv2D(64) + Conv2D(64)            │
│      ↓                              │
│  Conv2D(3, sigmoid)                 │
│      ↓                              │
│  Output (256×256×3)                 │
└─────────────────────────────────────┘
    ↓
Postprocess
    ├─→ Denormalize to [0, 255]
    └─→ Resize to original size
    ↓
Output: Denoised Image
```

---

## Hybrid Pipeline

```
Input Image (RGB)
    ↓
┌─────────────────────────────────┐
│     Stage 1: FFT Preprocessing  │
│                                 │
│  Apply FFT to each channel      │
│      ↓                          │
│  Butterworth filter (cutoff 35%)│
│      ↓                          │
│  Inverse FFT                    │
│      ↓                          │
│  FFT Denoised Image             │
└─────────────┬───────────────────┘
              │
              ↓
┌─────────────────────────────────┐
│  Stage 2: DL Refinement         │
│                                 │
│  Preprocess (resize, normalize) │
│      ↓                          │
│  Lighter U-Net                  │
│  (32→64→128 filters)            │
│      ↓                          │
│  Postprocess                    │
│      ↓                          │
│  DL Refined Image               │
└─────────────┬───────────────────┘
              │
              ↓
┌─────────────────────────────────┐
│  Stage 3: Weighted Combination  │
│                                 │
│  final = 0.4 × FFT +            │
│          0.6 × DL               │
│      ↓                          │
│  Clip to [0, 255]               │
└─────────────┬───────────────────┘
              │
              ↓
    Output: Denoised Image
```

---

## File System Structure

```
project/
│
├── app.py                    # Main Flask application
├── requirements.txt          # Python dependencies
├── start.bat                 # Windows quick start
├── .gitignore               # Git ignore rules
│
├── README.md                # Full documentation
├── QUICK_START.md           # Quick start guide
├── PROJECT_SUMMARY.md       # Project summary
├── PRESENTATION_NOTES.md    # Presentation guide
├── TROUBLESHOOTING.md       # Troubleshooting guide
├── ARCHITECTURE.md          # This file
│
├── models/                  # Core algorithms
│   ├── __init__.py
│   ├── fft_denoiser.py
│   ├── deep_learning_denoiser.py
│   └── hybrid_denoiser.py
│
├── templates/               # HTML templates
│   ├── index.html          # Main interface
│   └── train.html          # Training interface
│
├── dataset/                 # Training data (user provides)
│   ├── noisy/              # Noisy images
│   └── original_png/       # Clean images
│
├── trained_models/          # Saved models
│   ├── dl_model.h5
│   ├── dl_model_history.json
│   ├── hybrid_model.h5
│   └── hybrid_model_history.json
│
├── uploads/                 # Temporary uploads
│
├── static/                  # Static files
│   └── results/            # Generated results
│
├── test_results/            # Test outputs
│
├── train_models.py          # CLI training script
├── test_models.py           # Testing suite
└── create_sample_dataset.py # Sample data generator
```

---

## Technology Stack

```
┌─────────────────────────────────────────────────────────┐
│                    Frontend Layer                        │
├─────────────────────────────────────────────────────────┤
│  HTML5, JavaScript (ES6), TailwindCSS, Font Awesome    │
│  Chart.js (for training visualization)                  │
└─────────────────────────────────────────────────────────┘
                          ↕
┌─────────────────────────────────────────────────────────┐
│                    Backend Layer                         │
├─────────────────────────────────────────────────────────┤
│  Flask 3.0.0 (Web Framework)                            │
│  Werkzeug (WSGI utilities)                              │
└─────────────────────────────────────────────────────────┘
                          ↕
┌─────────────────────────────────────────────────────────┐
│                   Processing Layer                       │
├─────────────────────────────────────────────────────────┤
│  TensorFlow 2.15.0 (Deep Learning)                      │
│  Keras (High-level API)                                 │
│  SciPy 1.11.4 (FFT operations)                          │
│  OpenCV 4.8.1 (Image processing)                        │
│  NumPy 1.24.3 (Numerical operations)                    │
│  Pillow 10.1.0 (Image I/O)                              │
│  Matplotlib 3.8.2 (Visualization)                       │
└─────────────────────────────────────────────────────────┘
```

---

## API Request/Response Format

### POST /api/denoise

**Request:**
```
Content-Type: multipart/form-data

Fields:
  - image: File (PNG/JPG/JPEG)
  - model: String ("fft" | "deep_learning" | "hybrid")
```

**Response:**
```json
{
  "original": "data:image/png;base64,...",
  "denoised": "data:image/png;base64,...",
  "metrics": {
    "mse_noisy": 1234.56,
    "mse_denoised": 234.56,
    "psnr_noisy": 28.45,
    "psnr_denoised": 34.23
  },
  "processing_time": 0.523,
  "intermediate_results": {
    "magnitude_spectrum": "data:image/png;base64,...",
    "filtered_spectrum": "data:image/png;base64,...",
    ...
  }
}
```

### POST /api/train

**Request:**
```
Content-Type: multipart/form-data

Fields:
  - model: String ("deep_learning" | "hybrid")
  - epochs: Integer
  - noisy_dir: String (path)
  - clean_dir: String (path)
```

**Response:**
```json
{
  "message": "Model trained successfully",
  "history": {
    "loss": [0.123, 0.098, 0.087, ...],
    "val_loss": [0.145, 0.112, 0.095, ...],
    "mae": [0.089, 0.076, 0.068, ...],
    "val_mae": [0.095, 0.081, 0.073, ...],
    "epochs": 30
  }
}
```

---

## Memory Management

```
Image Processing Memory Flow:

1. Upload (Browser)
   Size: Original file size (< 16MB)
   
2. Decode (Flask)
   Size: Width × Height × 3 × 1 byte
   Example: 1024×1024×3 = 3MB
   
3. Process (Model)
   FFT: 2× image size (complex numbers)
   DL: 4× image size (batch + gradients)
   Hybrid: 6× image size (both methods)
   
4. Encode (Flask)
   Size: ~1.3× image size (base64)
   
5. Transfer (HTTP)
   Size: JSON + base64 images
   
6. Display (Browser)
   Size: Decoded images in memory
```

---

## Performance Characteristics

```
┌──────────────┬──────────┬──────────┬──────────┬──────────┐
│   Method     │   Time   │  Memory  │ Quality  │ Training │
├──────────────┼──────────┼──────────┼──────────┼──────────┤
│ FFT          │  0.1-0.5s│   Low    │   Good   │   None   │
│ Deep Learning│  0.5-2.0s│  Medium  │   High   │ Required │
│ Hybrid       │  0.8-2.5s│   High   │  Highest │ Required │
└──────────────┴──────────┴──────────┴──────────┴──────────┘

Image Size Impact:
  256×256:   Fast processing
  512×512:   2-4× slower
  1024×1024: 4-8× slower

Hardware Impact:
  CPU: Baseline performance
  GPU: 5-10× faster for DL models
  RAM: 8GB minimum, 16GB recommended
```

---

## Security Considerations

```
Implemented:
  ✓ File type validation (PNG/JPG/JPEG only)
  ✓ File size limit (16MB)
  ✓ Secure filename handling
  ✓ Input sanitization
  ✓ Error handling

Recommended for Production:
  ○ User authentication
  ○ Rate limiting
  ○ HTTPS encryption
  ○ CSRF protection
  ○ Input validation on all endpoints
  ○ Secure file storage
  ○ API key authentication
```

---

This architecture provides a clean separation of concerns, making the system maintainable, testable, and scalable.
