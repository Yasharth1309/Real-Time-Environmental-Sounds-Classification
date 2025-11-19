# 🎧 Environmental Sound Detection – Real-Time Deep Learning App

This project is a complete **environmental sound classification system** able to identify
real-world sounds such as:

- 🐶 Dog Bark  
- 🚨 Siren  
- 🔫 Gunshot  
- 🚧 Jackhammer  
- 🚗 Car Horn  
- 🎵 Street Music  
- 🧒 Children Playing  
- 🔩 Drilling  
- 🎧 Air Conditioner  
- 🚘 Engine Idling  

Built using a **custom-trained Convolutional Neural Network (CNN)** on UrbanSound8K  
and deployed as a **real-time Streamlit application**.

---

## 🚀 Features

### ✔ Real-Time Detection (Microphone)
The system listens through your microphone and continuously predicts sound events.

### ✔ Upload Audio Files  
Supports **WAV/MP3** input with predictions, spectrogram, waveform, and top-3 classes.

### ✔ Record Audio  
Record directly from the browser and classify instantly.

### ✔ Beautiful Visualizations  
- Waveform plot  
- Mel-Spectrogram  
- Probability bars  
- JSON prediction breakdown  

### ✔ High Accuracy  
Custom CNN reaches **~94% accuracy** on validation.

---

## 🧠 Model Architecture
- Input: **128 × 173 mel-spectrogram**
- 4 Convolutional Blocks (ELU activation + BatchNorm + Dropout)
- GlobalAveragePooling + Dense layers
- Output: 10-class softmax

Saved model:  
