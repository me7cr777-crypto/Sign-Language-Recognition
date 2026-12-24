# ASL Recognition: Model Comparison and Discussion

**Task:** static ASL alphabet recognition, 29 classes (A-Z, `del`, `nothing`, `space`), 3,000 images per class, 200x200 RGB.
**Protocol:** block-based stratified split (50-frame blocks, 42/9/9 blocks per class = 2,100/450/450 images). The test set has 13,050 images (261 blocks). All models use the same split.
**Hardware:** NVIDIA Quadro T1000 (4 GB), WSL2 Ubuntu 24.04, TensorFlow, float32.

## Results

| Model | Input | Params | Epochs | Train time | Test acc. | Macro-F1 | Test errors (of 13,050) |
|---|---|---|---|---|---|---|---|
| ANN (fp32) | 64 px, `/255` | 13.25M | 60 | 588 s | 83.92% | 0.840 | ~2,100 |
| **CNN (fp32), default** | 128 px, `/255.0` | **1.24M** | 28 | 12,937 s (3.6 h) | **99.65%** | **0.9965** | **46** |
| EfficientNetB0 (fp32), challenger | 160 px, raw `[0, 255]` | 4.09M | 15 (4 head + 11 fine-tune) | 7,649 s (2.1 h) | 99.17% | 0.9917 | 108 |

The ANN used no augmentation. The CNN and EfficientNet use the same mild in-model augmentation (shift 4%, rotation 7 deg, zoom 8%, brightness, contrast). EfficientNet starts from ImageNet weights, fine-tunes the top 80 backbone layers and keeps BatchNorm frozen. EfficientNet rescales internally, so its input is never divided by 255.

## Engineering rationale

### 1. float32 only
- **ANN:** fp16 gave the same accuracy as fp32 (83.85% vs 83.92%) but took about 19.8 s/epoch against 9.8 s/epoch.
- **CNN:** a 2-epoch timing check gave 712 s/epoch in fp16 against 412 s in fp32 (0.58x, so 1.7x slower). The only gain was lower peak GPU memory (1.52 vs 1.97 GB).
- **Cause:** the T1000 is a Turing TU117 GPU without tensor cores, so fp16 adds casting overhead without a compute gain.
- **Stability:** no numerical instability was observed. fp32 was chosen because it is faster and no less accurate here. EfficientNet was trained only in fp32.

### 2. Why the CNN is the default
- It has the highest test accuracy (99.65% vs 99.17%) and the fewest parameters (1.24M, 3.3x fewer than EfficientNet).
- **Failed blocks:** all 46 CNN errors fall in at most 6 of 261 test blocks (4 blocks hold 44 of them). EfficientNet's top 10 error pairs (102 of 108 errors) span at most 16 blocks.
- **Caveat:** the accuracy margin is 0.48 points, about 62 images from roughly 10 blocks. It is a reasonable default on this split, not a statistically robust ranking.
- **Challenger:** the models mostly fail on different images (16 shared errors, 30 CNN-only, 92 EfficientNet-only). That makes EfficientNet a possible disagreement signal in the app (`--challenger`, `--require_agreement`). Its value is untested.
- **Inference speed:** not yet measured for either model. The app prints ms per inference at startup.

### 3. Leakage buckets: the score is not a leakage artifact
- 9.3% of test images have an identical dHash fingerprint in train, and 37.2% are within distance 2. These come from block boundaries.
- Accuracy does not fall as similarity to train rises. The CNN scores 99.26 / 99.67 / 100 / 99.51 / 98.52% for distance buckets 0 / 1-2 / 3-5 / 6-8 / 9+.
- Its weakest bucket is the farthest one (9+, n=881, 13 errors). EfficientNet is weakest on the near buckets (98.6-98.7%).
- dHash is coarse and the small buckets are noisy, so treat differences between buckets as indicative only.

### 4. Error clumping: confidence thresholds alone are not enough
- Errors come in whole blocks: CNN R->U (20, 2 blocks), G->H (15, 1 block), M->A (9, 1 block); EfficientNet M->N (37, of which 32 in one block).
- The wrong blocks are confidently wrong: CNN G->H averages 0.94 confidence, EfficientNet M->N 0.96. A confidence cutoff will not remove them.
- R->U (crossed vs. uncrossed fingers) is the only top pair shared by both models.

### 5. Windows CPU webcam latency (open)
- The first Windows CPU run reported about 5 s per inference. That is far above what a 1.24M-parameter CNN should need on CPU, which suggests a setup or threading issue and not the model itself. It has not been re-measured with the current threaded app.
- The app now has decoupled capture and inference, in-graph preprocessing, `--intra_threads`/`--inter_threads`, `--infer_every`, and a `--no_infer` mode to separate camera limits from model limits.
- Owner: teammate (continuing webcam tuning). Contract: RGB, 200x200 crop, `tf.image.resize` to 128 px (bilinear, antialias), `/255`.

## Limitations and next steps
- All results are in-distribution (one dataset, one split). No external real-world test set has been recorded yet, so webcam accuracy is unknown.
- Quick sanity check planned on the hard classes R, U, G, H, M, N, using the app's snapshot keys and `evaluate_external.py` (with `--also_flipped` to check handedness).
- Open app questions: hand mirroring, framing of the region of interest, and whether `del`/`space` gestures match the dataset.

## 🎥 Try the Project Using Your Webcam

Want to try our Sign Language Recognition system yourself? You can run it locally using your computer's webcam!

### 🚀 Quick Start (Windows)

**Step 1: Download the Project**

Download the repository by clicking the green **Code** button and selecting **Download ZIP**.

**Step 2: Extract the Files**

Extract the downloaded ZIP file and open the project folder.

**Step 3: Open the Webcam Application**

Navigate to the `asl_app` folder.

**Step 4: Run the Application**

Double-click the following file:

`run_webcam.bat`

The application will automatically launch the webcam interface.

**Step 5: Start Recognizing Signs!**

- Show your hand in front of the webcam.
- Keep your hand inside the green detection box.
- The system will predict the corresponding ASL sign in real time.

### 🧠 Available Pre-trained Models

The project includes two trained models:

- **CNN:** `cnn_baseline_best.keras`
- **EfficientNetB0:** `effnetb0_baseline_best.keras`

### ⚙️ Requirements

- Windows operating system.
- Python installed.
- Working webcam.
- Required Python libraries.

**Note:** Keep the `.keras` model files in the expected project directory. Do not move or rename them.
