Face Recognition System using MTCNN + FaceNet

This project implements an end-to-end face detection and face recognition system using MTCNN for face detection and FaceNet for face embedding extraction.

The system supports:

Training with only 2 images per person

Image-based face recognition

Real-time webcam face recognition

Open-set recognition (Unknown face handling)

Comprehensive evaluation metrics for model comparison

This project is designed to be run locally in VS Code (not Google Colab).

📌 Key Features

Face Detection using MTCNN

Face Embedding using FaceNet

Lightweight “trained model” using embedding database

Unknown face rejection using threshold + margin

Real-time webcam recognition

Extensive evaluation metrics:

Accuracy, Precision, Recall, F1

FAR, FRR, AUC, EER

Rank-1 Accuracy

Timing & performance metrics (FPS, latency, throughput)

📁 Project Structure
FaceTrack ML Model/
│
├── main.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── train/
│   │   ├── Person1/
│   │   │   ├── 1.jpg
│   │   │   └── 2.jpg
│   │   ├── Person2/
│   │   │   ├── 1.jpg
│   │   │   └── 2.jpg
│   │
│   └── test/
│       ├── Person1/
│       │   └── test1.jpg
│       └── Unknown/
│           └── unknown1.jpg
│
├── models/
│   └── embeddings.pkl   (generated after training)
│
└── src/
    ├── __init__.py
    ├── config.py
    ├── face_detector.py
    ├── face_embedder.py
    ├── trainer.py
    ├── recognizer.py
    ├── webcam_recognition.py
    └── evaluate.py

⚙️ Requirements

Python 3.8 – 3.11

Webcam (for real-time testing)

All required libraries are listed in requirements.txt.

🛠️ Installation
1️⃣ Clone the Repository
git clone <your-repository-url>
cd FaceTrack-ML-Model

2️⃣ Create Virtual Environment (Recommended)
python -m venv venv


Activate it:

Windows

venv\Scripts\activate


Linux / macOS

source venv/bin/activate

3️⃣ Install Dependencies
pip install -r requirements.txt


Verify installation:

python -c "import mtcnn, cv2, keras_facenet; print('All dependencies installed')"

📷 Dataset Preparation (IMPORTANT)
Training Data

Exactly 2 images per person

One folder per identity

Folder name = label

data/train/
├── Ronaldo/
│   ├── 1.jpg
│   └── 2.jpg
├── Messi/
│   ├── 1.jpg
│   └── 2.jpg

Test Data

Include both known and unknown faces.

data/test/
├── Ronaldo/
│   └── test1.jpg
├── Unknown/
│   └── unknown1.jpg


⚠️ The Unknown folder is mandatory for FAR / FRR / open-set evaluation.

▶️ How to Run the Project (Correct Order)

⚠️ Always run commands from the project root directory

1️⃣ Train the Model (Generate Embeddings)
python -m src.trainer


This will:

Detect faces

Extract FaceNet embeddings

Save the trained model to:

models/embeddings.pkl

2️⃣ Test Recognition on Images (Sanity Check)
python main.py


You will see:

Predicted identity

Cosine distance

Image displayed with overlay

3️⃣ Run Real-Time Webcam Recognition
python -m src.webcam_recognition


Webcam opens

Recognized faces show name

Unknown faces show “Unknown”

Press Q to quit

4️⃣ Evaluate the Model (Metrics)
python -m src.evaluate


Metrics computed:

Accuracy

Precision / Recall / F1

FAR / FRR

AUC / EER

Rank-1 Accuracy

Detection, embedding & matching time

FPS statistics

Throughput & latency

🧠 How Recognition Works (Concept)

MTCNN detects and crops the face

FaceNet converts the face into a 128-D embedding

Recognition is done using cosine distance

A face is labeled Unknown if:

Distance > threshold OR

Distance margin between best & second-best match is too small

This is standard industry practice for biometric systems.

🧪 Configuration

You can tune recognition behavior in:

src/config.py

DISTANCE_THRESHOLD = 0.55
IMAGE_SIZE = (160, 160)


Lower threshold → more strict (fewer false accepts)

❗ Common Issues & Fixes
Issue	Solution
Import errors	Always run with python -m src.<file>
Unknown faces recognized	Lower threshold or improve lighting
No face detected	Use clearer, frontal images
Low FPS	Reduce resolution or improve lighting

🚀 Possible Extensions

Face anti-spoofing

Attendance system integration

REST API (FastAPI)

GPU benchmarking

Temporal smoothing for video

CSV export of recognition logs

📄 License

This project is intended for academic and research use.

👤 Author

Developed as part of the FaceTrack – Video Stream Attendance Management System.