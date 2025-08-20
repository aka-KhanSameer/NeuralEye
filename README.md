# NeuralEye

NeuralEye is a **Python-based AI application** leveraging the YOLOv5 model to perform real-time object detection or image processing tasks through the `app.py` interface.

---

## 🧩 Architecture & Components

- `app.py` – Main entry point for running the application (web server, CLI interface, or script-based usage)
- `process.py` – Core logic for processing images (loading the model, detection, preprocessing, post-processing)
- `utils.py` – Utility/helper functions for tasks like file handling, formatting, or image I/O
- `clear_temp.py` – Clears temporary files or cache directories generated during runtime
- `yolov5s.pt` – Pretrained YOLOv5 small model (for object detection tasks)
- `requirements.txt` – Lists Python dependencies required to run the app

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/aka-KhanSameer/NeuralEye.git
   cd NeuralEye
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Usage

Run the main application:
```bash
python app.py
```

To clear temporary files generated during processing:
```bash
python clear_temp.py
```

---

## ✨ Features & Highlights

- **YOLOv5-based image detection** using `yolov5s.pt`
- Modular structure for easy customization or extension
- Helper utilities to manage file I/O and housekeeping

---

## 📌 Example Workflow

1. Start the app:
   ```bash
   python app.py
   ```

2. Provide an image (through CLI input, upload, etc.)

3. `process.py` processes the image and runs object detection

4. Output is saved, displayed, or returned based on app behavior

---

## 🔮 Future Enhancements

- Add documentation on input/output API (CLI options or endpoints)
- Enhance logging and error handling
- Bundle model download or version management
- Support for multiple model architectures (e.g., YOLOv8, custom-trained models)

---

## 🤝 Contribution

Contributions are welcome! Please fork the repository, make your changes, and submit a pull request.  
For major updates or features, feel free to open an issue so we can align on direction and ensure compatibility.

---

## 📄 License

MIT © Sameer Khan
