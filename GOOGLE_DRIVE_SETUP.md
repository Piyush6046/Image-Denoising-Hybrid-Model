# 📁 Google Drive Dataset Setup Guide

## Using Your Google Drive Dataset

Your project folder structure should match the Google Drive dataset you mentioned:
```
dataset/
├── noisy/          # Noisy images
└── original_png/   # Clean/ground truth images
```

## Option 1: Download from Google Drive (Recommended)

### Step 1: Access Your Dataset
1. Go to: https://drive.google.com/drive/folders/16m2Rskx1yZ92DcEwC9AuA63GF4SD3c6R?usp=sharing
2. Download the entire folder or specific folders

### Step 2: Extract to Project
1. Create `dataset` folder in your project:
   ```bash
   mkdir dataset
   ```

2. Place your folders inside:
   ```
   project/
   └── dataset/
       ├── noisy/
       │   ├── image_001.png
       │   ├── image_002.png
       │   └── ...
       └── original_png/
           ├── image_001.png
           ├── image_002.png
           └── ...
   ```

### Step 3: Verify Structure
```bash
# Check noisy images
dir dataset\noisy

# Check clean images  
dir dataset\original_png
```

## Option 2: Mount Google Drive (If using Colab)

If you want to train in Google Colab:

```python
from google.colab import drive
drive.mount('/content/drive')

# Update paths in training
noisy_dir = '/content/drive/MyDrive/your_folder/noisy'
clean_dir = '/content/drive/MyDrive/your_folder/original_png'
```

## Option 3: Use Subset for Quick Testing

If the full dataset is too large:

1. **Copy a subset** (e.g., 50-100 image pairs)
2. **Place in local dataset folder**
3. **Train with smaller dataset** for faster results

```bash
# Copy first 50 images
# From noisy folder
copy dataset\noisy\*.png dataset\noisy_subset\ /L

# From clean folder
copy dataset\original_png\*.png dataset\clean_subset\ /L
```

## Dataset Requirements

### File Format
- **Supported**: PNG, JPG, JPEG
- **Recommended**: PNG for lossless quality

### File Naming
- **Important**: Noisy and clean images should have **matching filenames**
- Example:
  ```
  noisy/image_001.png  ←→  original_png/image_001.png
  noisy/image_002.png  ←→  original_png/image_002.png
  ```

### Image Size
- **Any size** is acceptable
- Images will be resized to **256×256** during training
- Larger images take more time to load

### Minimum Dataset Size
- **For testing**: 10-20 pairs
- **For decent results**: 50-100 pairs
- **For best results**: 200+ pairs

## Training with Your Dataset

### Using Command Line
```bash
python train_models.py dataset/noisy dataset/original_png
```

### Using Web Interface
1. Start the app: `python app.py`
2. Go to: http://localhost:5000/train
3. Enter paths:
   - Noisy dir: `dataset/noisy`
   - Clean dir: `dataset/original_png`
4. Click "Start Training"

## Troubleshooting

### "Directory not found"
**Solution**: Check paths are correct
```bash
# Verify paths exist
dir dataset\noisy
dir dataset\original_png
```

### "No images found"
**Solution**: Check file extensions
- Ensure files are `.png`, `.jpg`, or `.jpeg`
- Check files aren't corrupted

### "Mismatched image pairs"
**Solution**: Ensure matching filenames
- Sort both folders
- Verify each noisy image has corresponding clean image

### "Out of memory during training"
**Solutions**:
1. Use fewer images (50-100 instead of all)
2. Reduce batch size in code
3. Close other applications

## Performance Tips

### For Faster Training
1. **Use subset**: 50-100 images trains in 10-15 minutes
2. **Reduce epochs**: 20-30 epochs often sufficient
3. **Use GPU**: If available (TensorFlow auto-detects)

### For Better Quality
1. **More images**: 200+ pairs
2. **More epochs**: 50+ epochs
3. **Higher quality images**: PNG format, good resolution

## Example Training Session

```bash
# 1. Verify dataset
dir dataset\noisy | find /c ".png"
# Output: 150 images

dir dataset\original_png | find /c ".png"
# Output: 150 images

# 2. Start training
python train_models.py

# 3. Select option 3 (both models)
# 4. Enter 30 epochs
# 5. Wait 15-20 minutes
# 6. Models saved to trained_models/
```

## After Training

### Test Your Models
```bash
python test_models.py
```

### Use in Web App
```bash
python app.py
# Go to http://localhost:5000
# Upload test image
# Select model (FFT/DL/Hybrid)
# See results!
```

## Dataset Statistics

Your Google Drive dataset likely contains:
- **Multiple datasets**: SIDD, Mi3, NIND
- **Total images**: 200-300+ pairs
- **Image types**: Real-world noisy photos
- **Noise types**: Sensor noise, low-light noise

This is **excellent** for training robust denoising models!

## Quick Start Checklist

- [ ] Download dataset from Google Drive
- [ ] Extract to `project/dataset/` folder
- [ ] Verify folder structure (noisy/ and original_png/)
- [ ] Check file count matches
- [ ] Run `python train_models.py`
- [ ] Wait for training to complete
- [ ] Test with `python app.py`

---

**Your dataset is ready! Start training and get great results! 🚀**
