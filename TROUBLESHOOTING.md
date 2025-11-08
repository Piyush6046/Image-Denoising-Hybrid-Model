# 🔧 Troubleshooting Guide

## Common Issues and Solutions

---

## 🚨 Installation Issues

### Issue: `pip install` fails
**Symptoms:** Error messages during `pip install -r requirements.txt`

**Solutions:**
1. **Update pip:**
   ```bash
   python -m pip install --upgrade pip
   ```

2. **Install packages one by one:**
   ```bash
   pip install flask
   pip install numpy
   pip install opencv-python
   pip install tensorflow
   pip install scipy
   pip install Pillow
   ```

3. **Use specific versions:**
   ```bash
   pip install tensorflow==2.15.0
   ```

4. **Try without version constraints:**
   - Edit `requirements.txt` and remove version numbers
   - Run `pip install -r requirements.txt` again

---

## 🚨 Application Startup Issues

### Issue: `python app.py` fails with ModuleNotFoundError
**Symptoms:** `ModuleNotFoundError: No module named 'flask'` or similar

**Solution:**
```bash
# Make sure you're in the project directory
cd c:\Users\Piyush\Downloads\project

# Install requirements
pip install -r requirements.txt

# Try again
python app.py
```

### Issue: Port 5000 already in use
**Symptoms:** `Address already in use` or `Port 5000 is in use`

**Solutions:**
1. **Use a different port:**
   - Edit `app.py`, change the last line:
   ```python
   app.run(debug=True, host='0.0.0.0', port=5001)
   ```
   - Access at `http://localhost:5001`

2. **Kill the process using port 5000:**
   ```bash
   # Windows
   netstat -ano | findstr :5000
   taskkill /PID <PID_NUMBER> /F
   ```

### Issue: Template not found
**Symptoms:** `TemplateNotFound: index.html`

**Solution:**
- Ensure you're running from the project root directory
- Check that `templates/` folder exists with `index.html` and `train.html`

---

## 🚨 Dataset Issues

### Issue: "Directory not found" error
**Symptoms:** Error when training: `Noisy directory not found`

**Solutions:**
1. **Create directories:**
   ```bash
   mkdir dataset
   mkdir dataset\noisy
   mkdir dataset\original_png
   ```

2. **Add images to both folders**

3. **Or create sample dataset:**
   ```bash
   python create_sample_dataset.py
   ```

### Issue: "No images found in dataset"
**Symptoms:** Training fails with "Found 0 images"

**Solutions:**
1. **Check file extensions:**
   - Ensure images are `.png`, `.jpg`, or `.jpeg`
   - Rename if necessary

2. **Check file permissions:**
   - Make sure files are readable

3. **Verify directory structure:**
   ```
   dataset/
   ├── noisy/
   │   ├── image_001.png
   │   ├── image_002.png
   │   └── ...
   └── original_png/
       ├── image_001.png
       ├── image_002.png
       └── ...
   ```

---

## 🚨 Model Issues

### Issue: "Model not trained" error
**Symptoms:** Error when selecting Deep Learning or Hybrid model

**Solutions:**
1. **Use FFT method instead** (no training required)

2. **Train the models:**
   ```bash
   python train_models.py
   ```

3. **Or train via web interface:**
   - Go to http://localhost:5000/train
   - Configure and start training

### Issue: Training fails with "Out of Memory"
**Symptoms:** `ResourceExhaustedError` or system freezes

**Solutions:**
1. **Reduce batch size:**
   - Edit training script
   - Change `batch_size=8` to `batch_size=4` or `batch_size=2`

2. **Use fewer images:**
   - Training script uses first 100 images
   - Reduce this number in the code

3. **Close other applications:**
   - Free up RAM
   - Close browser tabs, etc.

4. **Reduce image size:**
   - Models resize to 256×256 by default
   - This is already optimized

### Issue: Training is very slow
**Symptoms:** Training takes hours

**Solutions:**
1. **Reduce epochs:**
   - Use 20-30 epochs instead of 50
   - Still gives reasonable results

2. **Use fewer images:**
   - 50 images is enough for testing

3. **Use GPU if available:**
   - TensorFlow will auto-detect GPU
   - Install `tensorflow-gpu` if you have CUDA

4. **Be patient:**
   - CPU training is slow (10-30 minutes normal)
   - This is expected behavior

---

## 🚨 Upload Issues

### Issue: "No file selected" error
**Symptoms:** Error when clicking Denoise button

**Solution:**
- Make sure you've selected an image file first
- Click the upload area and choose a file

### Issue: "Invalid file type" error
**Symptoms:** Upload rejected

**Solution:**
- Use PNG, JPG, or JPEG files only
- Convert other formats first

### Issue: "File too large" error
**Symptoms:** Upload fails for large images

**Solutions:**
1. **Resize image before uploading:**
   - Use any image editor
   - Reduce to reasonable size (< 5MB)

2. **Increase upload limit:**
   - Edit `app.py`
   - Change: `app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024`  # 32MB

---

## 🚨 Processing Issues

### Issue: Denoising fails with error
**Symptoms:** Error message after clicking Denoise

**Solutions:**
1. **Check browser console:**
   - Press F12
   - Look at Console tab for errors

2. **Check server logs:**
   - Look at terminal where `python app.py` is running
   - Read error messages

3. **Try different image:**
   - Some images may cause issues
   - Try a simple test image

4. **Restart application:**
   ```bash
   # Stop with Ctrl+C
   # Start again
   python app.py
   ```

### Issue: Results not showing
**Symptoms:** Processing completes but no images appear

**Solutions:**
1. **Check browser console** (F12)
2. **Refresh page** (Ctrl+F5)
3. **Try different browser**
4. **Clear browser cache**

---

## 🚨 Display Issues

### Issue: Images not displaying
**Symptoms:** Broken image icons or blank spaces

**Solutions:**
1. **Check browser console** for errors
2. **Ensure base64 encoding is working:**
   - Check server logs
   - Look for encoding errors

3. **Try different image format:**
   - Use PNG instead of JPG

### Issue: Metrics showing NaN or Infinity
**Symptoms:** PSNR shows "inf" or "NaN"

**Solutions:**
1. **This happens when images are identical:**
   - MSE = 0, causing division by zero
   - Actually a good sign (perfect denoising)!

2. **Code already handles this:**
   - Shows 100 dB PSNR for perfect match

---

## 🚨 Training Interface Issues

### Issue: Training progress not updating
**Symptoms:** Stuck on "Training in progress..."

**Solutions:**
1. **Be patient:**
   - Training takes time (10-30 minutes)
   - No real-time updates (by design)

2. **Check server logs:**
   - Terminal shows actual progress
   - Look for epoch updates

3. **Wait for completion:**
   - Page will update when done

### Issue: Training curves not showing
**Symptoms:** Charts don't appear after training

**Solutions:**
1. **Check if Chart.js loaded:**
   - Look at browser console
   - May need internet for CDN

2. **Refresh page after training completes**

3. **Check training history:**
   - Look in `trained_models/` folder
   - Should have `*_history.json` files

---

## 🚨 Performance Issues

### Issue: Application is slow
**Symptoms:** Long processing times

**Solutions:**
1. **This is normal for:**
   - Deep Learning models (0.5-2 seconds)
   - Large images
   - CPU processing

2. **To improve:**
   - Use smaller images
   - Use FFT method (faster)
   - Close other applications

### Issue: Browser freezes
**Symptoms:** Page becomes unresponsive

**Solutions:**
1. **Wait a moment:**
   - Processing may take time
   - Check if loading indicator shows

2. **Refresh page** if truly frozen

3. **Reduce image size** before uploading

---

## 🚨 Windows-Specific Issues

### Issue: `start.bat` doesn't work
**Symptoms:** Batch file fails or closes immediately

**Solutions:**
1. **Run from Command Prompt:**
   ```bash
   cd c:\Users\Piyush\Downloads\project
   start.bat
   ```

2. **Or run commands manually:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   python app.py
   ```

### Issue: Python not found
**Symptoms:** `'python' is not recognized`

**Solutions:**
1. **Add Python to PATH:**
   - Reinstall Python
   - Check "Add to PATH" option

2. **Use full path:**
   ```bash
   C:\Python39\python.exe app.py
   ```

3. **Use `py` command:**
   ```bash
   py app.py
   ```

---

## 🚨 TensorFlow Issues

### Issue: TensorFlow installation fails
**Symptoms:** Error installing tensorflow

**Solutions:**
1. **Check Python version:**
   - TensorFlow 2.15 requires Python 3.8-3.11
   - Upgrade/downgrade Python if needed

2. **Install CPU version explicitly:**
   ```bash
   pip install tensorflow-cpu==2.15.0
   ```

3. **Try older version:**
   ```bash
   pip install tensorflow==2.13.0
   ```

### Issue: TensorFlow warnings
**Symptoms:** Many warning messages when running

**Solution:**
- These are usually harmless
- Suppress with:
  ```python
  import os
  os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
  ```
- Add to top of `app.py`

---

## 🚨 Quick Fixes

### Reset Everything
```bash
# Delete virtual environment
rmdir /s venv

# Delete trained models
del trained_models\*.h5
del trained_models\*.json

# Reinstall
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Test Individual Components
```bash
# Test FFT only
python test_models.py

# Test imports
python -c "import tensorflow; import cv2; import flask; print('All imports OK')"

# Test dataset
python -c "import os; print(len(os.listdir('dataset/noisy')))"
```

### Check Versions
```bash
python --version
pip --version
pip list | findstr tensorflow
pip list | findstr opencv
pip list | findstr flask
```

---

## 📞 Emergency Presentation Mode

If nothing works and presentation is in 1 hour:

### Plan A: Use FFT Only
1. FFT always works (no training needed)
2. Demo FFT denoising
3. Explain other methods theoretically
4. Show code instead of running

### Plan B: Use Screenshots
1. Take screenshots now while it works
2. Use screenshots in presentation
3. Walk through the interface
4. Explain what would happen

### Plan C: Code Walkthrough
1. Open code files
2. Explain algorithms
3. Show architecture
4. Draw diagrams on board

### Plan D: Theoretical Presentation
1. Explain FFT theory
2. Explain U-Net architecture
3. Explain Hybrid approach
4. Show mathematical formulas
5. Discuss results from testing

---

## 🆘 Last Resort

If absolutely nothing works:

1. **Explain the situation honestly:**
   - "I had technical difficulties"
   - "Let me explain the theory instead"

2. **Show your understanding:**
   - Explain algorithms clearly
   - Draw diagrams
   - Discuss implementation

3. **Show the code:**
   - Walk through key functions
   - Explain design decisions
   - Demonstrate knowledge

4. **Use backup materials:**
   - Screenshots
   - Diagrams
   - Pseudocode

**Remember:** Understanding is more important than a working demo!

---

## ✅ Prevention Checklist

**Before Presentation:**
- [ ] Test everything once
- [ ] Take screenshots as backup
- [ ] Have test images ready
- [ ] Know where code files are
- [ ] Understand all algorithms
- [ ] Prepare theoretical explanation
- [ ] Charge laptop fully
- [ ] Have backup power source
- [ ] Arrive early to test on presentation computer

---

## 📞 Getting Help

### Check Logs
- **Server logs:** Terminal where `python app.py` runs
- **Browser logs:** F12 → Console tab
- **Python errors:** Read full stack trace

### Debug Mode
Already enabled in `app.py`:
```python
app.run(debug=True, ...)
```
This shows detailed error messages.

### Test Components
Use `test_models.py` to verify each component works.

---

**Stay calm! Most issues have simple solutions. Good luck! 🍀**
