# Bharatanatyam Mudra Identification (MediaPipe + scikit‑learn)

**Goal.** Build a small, reproducible system that recognizes single‑hand Bharatanatyam mudras in real time using hand landmarks from MediaPipe and a light scikit‑learn classifier. The live demo runs from a webcam; the training pipeline runs in Google Colab.

---

## Project summary

- **Data.** `Samarth0710/bharatanatyam-mudra-dataset-split` on Hugging Face. I keep only `single_hand` examples and focus on **12** well‑covered mudras for the MVP. 
- **Features.** 21 hand landmarks × (x, y, z) → 63 floats per image, normalized by wrist anchor and scale.
- **Model.** `StandardScaler` → `MLPClassifier` inside a scikit‑learn `Pipeline` (Adam solver chosen after a quick comparison).
- **Validation.** Stratified split from the training features (80/20) to tune and select; keep the official test only for a final check.
- **Live demo.** Minimal OpenCV + MediaPipe runtime script that loads the saved pipeline and streams predictions from the laptop camera. :contentReference[oaicite:1]{index=1}

---

## Mudras used in the MVP (12)

Aralam, Ardhapathaka, Hamsasyam, Kapith, Katrimukha, Mrigasirsha, Mukulam, Pathaka, Sarpasirsha, Shukatundam, Tamarachudam, Trishulam

---

## Why this approach

- MediaPipe landmarks strip away background and lighting, which keeps the model small and fast.
- A simple MLP on top of normalized landmarks is fast to train and easy to explain.
- The 12‑label scope gives good coverage for a clean demo and leaves room to expand later (rest of single‑hand, then two‑hand). Additionally, it also helps with reproducability for future users. Instructions on how to use and run the notebook are also written in the Mudra_Identification Notebook itself. 

---

## Data sources

- **Primary:** `Samarth0710/bharatanatyam-mudra-dataset-split` (train and test splits).  
  I filter rows with `gesture_type == "single_hand"` and limit to 12 labels with the strongest coverage for the MVP.

**Notes about the official test split**
- The test split is **small and uneven** for some classes (several single‑digit supports). I avoid tuning on it; it is a last sanity check.

---

## End‑to‑end pipeline

1) **Load splits** → filter to `single_hand` → align test labels to those seen in train.  
2) **Extract features** from images with MediaPipe Hands (21 landmarks, normalized).  
3) **Build `df_train` / `df_test`** with 63 feature columns (`f0..f62`) plus target `y` (the human label).  
4) **Make a stratified validation split** from `df_train` → `df_tr` and `df_val` (80/20).  
5) **Train baseline**: MLP with Adam vs SGD+momentum on `df_tr` → pick the better on `df_val`.  
6) **Evaluate**: overall accuracy bars (train/val/test), per‑class F1 (val vs test), optional confusion matrix/ error gallery.  
7) **Save model** (`.joblib`) + `label_map.json`.  
8) **Live demo**: run `mudra_cam.py` locally with OpenCV + MediaPipe to classify from the webcam.

---

## Results (MVP, top‑12 single‑hand)

- **Validation (stratified 20%)**: accuracy ≈ **0.97**, macro‑F1 ≈ **0.97**.  
- **Official test (aligned to the 12 labels)**: accuracy ≈ **0.91** on ~74 images. Per‑class F1 is strong for most labels; a few low‑support classes are noisy (as expected).

**What the visuals show**
- **Class counts by split.** Training is reasonably balanced for the chosen 12; test is small and uneven.
- **Landmark overlays.** The hand skeletons look clean and centered; these are the features the MLP sees.
- **Accuracy bars (train/val/test).** Generalization is solid; no big overfit.
- **Per‑class F1 (val vs test).** Most labels hold up across splits; weak spots match low support or look‑alike poses.
- **Optional:** confusion matrix or error gallery to see which mudras get mixed up and why.

---

## Reproducible Colab setup (short)

> I recommend **Python 3.10** in Colab for smoother MediaPipe installs.

```python
# env (run once per session)
!pip install -q "datasets>=2.20,<2.22" "huggingface_hub~=0.23" "pillow~=10.3" \
               "pandas~=2.2" "tqdm~=4.66" "scikit-learn~=1.6" "joblib~=1.5"
!pip install -q "mediapipe~=0.10"
```
Save artifacts to Google Drive under "/content/drive/MyDrive/bharatanatyam-mudra-dataset":

features_single_hand/train_landmarks.csv, features_single_hand/test_landmarks.csv

models_sh_top12/mudra_mlp_top12.joblib, models_sh_top12/label_map.json

## Live webcam demo (local)
Keep mudra_cam.py, mudra_mlp_top12.joblib, and label_map.json in the same folder.

Create a clean conda env python 3.10:
```
conda create -n mudra python=3.10 -y
conda activate mudra
python -m pip install "opencv-python~=4.10" "mediapipe~=0.10" "scikit-learn==1.6.1" "joblib==1.5.2" "numpy==2.0.2"
python mudra_cam.py   # press q to quit
```
On macOS, you may need to allow Terminal to access the camera in System Settings → Privacy & Security → Camera.

The runtime script draws landmarks and overlays the predicted mudra with light temporal smoothing.

File will be titled: mudra_cam.py

## Key design choices

- **Why 12 labels:** a focused scope with good coverage produces a reliable demo and a clear story.
- **Why stratified validation:** keeps per‑class proportions similar in train and val so metrics are fair.
- **Why MLP on landmarks:** small, fast, stable for real‑time use; easy to tune without heavy compute.
- **Why Adam over SGD:** in this setting Adam converged faster and gave slightly higher macro‑F1 on the validation split.

## In the Future iterations I/You can 

- Add the rest of the single‑hand labels once more examples are available; then two‑hand mudras.
- Add a small webcam calibration set per weak class from your own camera to boost stability.
- Try light augmentation on the raw images before landmarking (angle and small scale jitter).
- Optionally calibrate confidence scores if you want to set a confidence gate in the demo UI.

## How to read the code cells

- Variable names are explicit and tied to the task (for example, feat_cols, train_use, plot_mudra_label_counts).
- Most helpers return small tables or arrays you can reuse in later cells.
- Visuals are simple and explain what they show in a short note under each plot.

## Sources and references

- Hand landmarks + gesture classification tutorial style
  - Nicholas Renotte, Hand Gesture Recognition (YouTube)
  - Computer Vision Engineer, Sign Language Detector (YouTube + GitHub)
  - HuggingFace, Saving and reloading a dataset (YouTube)
  - Nicholas Renotte, Sign Language Detection using ACTION RECOGNITION with Python | LSTM Deep Learning Model (YouTube)
  - Computer Vision Engineer, Sign language detection with Python and Scikit Learn | Landmark detection | Computer vision tutorial (YouTube)
  - https://github.com/sannidhayj20/MudraMingle/tree/main (GitHub)
  - https://www.iieta.org/journals/ria/paper/10.18280/ria.370317 (PDF Academic paper)
  - https://liberteresearch.org/wp-content/uploads/3-31.pdf (PDF Academic paper)
  - https://vidyaacademy.ac.in/naac/3/3.3/3.3.2/2_3.3.2.pdf (PDF Academic paper)
  - Mentors
  - Stack Overflow
  - Class Notebooks
  - My Leaf_Whisperer Project Files
  - GoogleColab Ai
  - Google
  - ChatGpt 

## Contact

Questions: Swathi — swathir_92@yahoo.com 
 




























