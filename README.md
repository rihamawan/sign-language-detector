# PSL Sign Language Recognition — From Scratch

A Pakistan Sign Language (PSL) word recognition system built **from scratch** in NumPy.
No TensorFlow / PyTorch layers are used in the model — every layer, the optimizer, and
the loss function are implemented manually in `mylib/`.

## Project Scope
- **50 Urdu words** (PSL signs)
- **21 video clips per word** = ~1,050 total clips
- **Video duration:** 1–4 seconds each
- **Approach:** uniform frame sampling → MediaPipe Holistic landmarks → custom LSTM

## Folder Structure
```
PAI-Project02/
├── Dataset/                  # raw videos: word_XX_xxxx/Xxxxx_YY.mov|mp4
├── frames/                   # 30 extracted frames per clip  (produced by 01)
├── processed/                # (30, 258) numpy landmark arrays (produced by 02)
├── models/                   # trained weights + label_map.json
├── mylib/                    # custom DL library (no pre-built layers)
│   ├── layers/               # Dense, LSTM, Dropout
│   ├── activations.py        # ReLU, Sigmoid, Tanh, Softmax
│   ├── losses.py             # CrossEntropy
│   ├── optimizers.py         # SGD, Adam
│   ├── initializers.py       # Xavier, He
│   └── model.py              # Sequential container + training loop
├── scripts/
│   ├── 01_extract_frames.py
│   ├── 02_extract_landmarks.py
│   ├── 03_build_dataset.py
│   ├── 04_train_model.py
│   ├── 05_evaluate.py
│   └── 06_realtime_demo.py
├── reports/                  # plots, confusion matrix, classification report
└── requirements.txt
```

## Pipeline
1. **Frame extraction** — uniformly sample 30 frames from each 1–4 s clip.
2. **Landmark extraction** — MediaPipe Holistic → 258-dim vector per frame
   (pose: 132 + left hand: 63 + right hand: 63).
3. **Custom LSTM** trained on `(30, 258)` sequences across 50 classes.
4. **Real-time demo** — webcam + MediaPipe + rolling 30-frame buffer + LSTM
   + Urdu Nastaleeq rendering.

## Rules of Engagement
- Allowed: NumPy, OpenCV, MediaPipe, scikit-learn, Matplotlib, Pillow.
- NOT allowed: `tf.keras.layers.*`, `torch.nn.*`, autograd, any pre-built model layer.

## How to Run
```bash
pip install -r requirements.txt
python scripts/01_extract_frames.py
python scripts/02_extract_landmarks.py
python scripts/03_build_dataset.py
python scripts/04_train_model.py
python scripts/05_evaluate.py
python scripts/06_realtime_demo.py
```
