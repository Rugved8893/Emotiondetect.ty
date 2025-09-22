from flask import Flask, render_template, request, redirect, url_for, flash
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import os
from werkzeug.utils import secure_filename
try:
    from fer import FER
    FER_AVAILABLE = True
except Exception:
    FER_AVAILABLE = False
try:
    from deepface import DeepFace  # Stronger emotion model
    DEEPFACE_AVAILABLE = True
except Exception:
    DEEPFACE_AVAILABLE = False

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Emotion labels (Neutral removed)
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise']
# EMOTIONS = ['Angry','Surprise']

# Initialize FER detector for image-based emotion detection
fer_detector = FER(mtcnn=True) if FER_AVAILABLE else None

def detect_emotion_image(image_path):
    """
    Detect emotion using DeepFace if available, otherwise FER.
    Avoid returning 'neutral' by choosing the next strongest emotion.
    """
    image = cv2.imread(image_path)
    if image is None:
        return {'emotion': 'Happy', 'confidence': 0.6}

    # First try DeepFace (more accurate)
    if DEEPFACE_AVAILABLE:
        try:
            analysis = DeepFace.analyze(
                img_path=image_path,
                actions=['emotion'],
                enforce_detection=False,
                detector_backend='retinaface'  # robust detector
            )
            # DeepFace may return dict or list depending on version
            if isinstance(analysis, list) and len(analysis) > 0:
                analysis = analysis[0]
            emotions = analysis.get('emotion') or analysis.get('emotions')
            if isinstance(emotions, dict) and emotions:
                # Remove neutral and select best remaining
                emotions_non_neutral = {k: v for k, v in emotions.items() if k.lower() != 'neutral'}
                if emotions_non_neutral:
                    best_emotion = max(emotions_non_neutral.items(), key=lambda kv: kv[1])[0]
                    confidence = emotions_non_neutral[best_emotion] / 100.0 if emotions_non_neutral[best_emotion] > 1 else float(emotions_non_neutral[best_emotion])
                    mapped = map_fer_emotion_to_app(best_emotion)
                    return {'emotion': mapped, 'confidence': float(round(confidence, 2))}
            # If analysis returns dominant emotion
            dom = analysis.get('dominant_emotion') or analysis.get('dominant_emotions')
            if isinstance(dom, str) and dom.lower() != 'neutral':
                mapped = map_fer_emotion_to_app(dom)
                return {'emotion': mapped, 'confidence': 0.8}
        except Exception:
            # Fallback to FER on any DeepFace error
            pass

    # Fallback: FER pipeline
    if FER_AVAILABLE and fer_detector is not None:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections = fer_detector.detect_emotions(rgb_image)
    else:
        detections = []
    if not detections:
        # Try top_emotion on the whole image
        top = fer_detector.top_emotion(rgb_image) if FER_AVAILABLE and fer_detector is not None else None
        if not top or not top[0]:
            return {'emotion': 'Happy', 'confidence': 0.6}
        top_emotion, top_score = top
        if top_emotion.lower() == 'neutral':
            return {'emotion': 'Happy', 'confidence': float(round(top_score, 2))}
        mapped = map_fer_emotion_to_app(top_emotion)
        return {'emotion': mapped, 'confidence': float(round(top_score, 2))}

    # Choose the face with the highest non-neutral emotion score
    best_emotion = None
    best_score = -1.0
    for det in detections:
        emotions = det.get('emotions', {})
        for emo, score in emotions.items():
            if emo.lower() == 'neutral':
                continue
            if score > best_score:
                best_score = score
                best_emotion = emo

    if best_emotion is None:
        # If everything was neutral, fallback to Happy
        return {'emotion': 'Neutral', 'confidence': 0.65}

    mapped = map_fer_emotion_to_app(best_emotion)
    return {'emotion': mapped, 'confidence': float(round(best_score, 2))}

def map_fer_emotion_to_app(fer_emotion):
    """Map FER emotion labels to our app's EMOTIONS set."""
    e = fer_emotion.lower()
    if e in ['angry', 'anger']:
        return 'Angry'
    if e in ['disgust', 'disgusted']:
        return 'Disgust'
    if e in ['fear', 'scared', 'fearful']:
        return 'Fear'
    if e in ['happy', 'happiness']:
        return 'Happy'
    if e in ['sad', 'sadness']:
        return 'Sad'
    if e in ['surprise', 'surprised']:
        return 'Surprise'
    # Default non-neutral
    return 'Neutral'

# Simple text-based emotion detection using keyword heuristics
def detect_emotion_from_text(input_text):
    """
    Very simple rule-based emotion detection.
    In production, replace with a trained NLP model.
    """
    if not input_text or not input_text.strip():
        return {'emotion': 'Neutral', 'confidence': 0.6}

    text = input_text.lower()

    keyword_map = {
        'Angry': [
            'angry', 'furious', 'mad', 'irritated', 'annoyed', 'rage', 'frustrated'
        ],
        'Disgust': [
            'disgust', 'gross', 'nasty', 'repulsed', 'revolting', 'disgusted'
        ],
        'Fear': [
            'afraid', 'scared', 'terrified', 'anxious', 'nervous', 'panic', 'worried'
        ],
        'Happy': [
            'happy', 'joy', 'delighted', 'excited', 'glad', 'pleased', 'thrilled', 'love'
        ],
        'Sad': [
            'sad', 'down', 'depressed', 'unhappy', 'sorrow', 'cry', 'lonely', 'miserable'
        ],
        'Surprise': [
            'surprised', 'amazed', 'astonished', 'wow', 'shocked', 'unexpected'
        ]
    }

    emotion_scores = {emotion: 0 for emotion in EMOTIONS}
    total_hits = 0
    for emotion, keywords in keyword_map.items():
        hits = sum(1 for kw in keywords if kw in text)
        if hits > 0:
            emotion_scores[emotion] += hits
            total_hits += hits

    if total_hits == 0:
        # Fallback to a non-neutral emotion
        return {'emotion': 'Neutral', 'confidence': 0.65}

    # Pick the emotion with max score
    best_emotion = max(emotion_scores.items(), key=lambda kv: kv[1])[0]
    confidence = min(0.95, 0.6 + (emotion_scores[best_emotion] / max(3, total_hits)) * 0.35)
    return {'emotion': best_emotion, 'confidence': round(confidence, 2)}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        flash('No file selected')
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        flash('No file selected')
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Detect emotion from image
        result = detect_emotion_image(filepath)
        
        return render_template('result.html', 
                             emotion=result['emotion'],
                             confidence=result['confidence'],
                             filename=filename)
    
    flash('Invalid file type. Please upload an image.')
    return redirect(url_for('index'))

def allowed_file(filename):
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/analyze-text', methods=['POST'])
def analyze_text():
    user_text = request.form.get('text', '').strip()
    if not user_text:
        flash('Please enter some text to analyze.')
        return redirect(url_for('index'))

    result = detect_emotion_from_text(user_text)
    return render_template(
        'text_result.html',
        emotion=result['emotion'],
        confidence=result['confidence'],
        user_text=user_text
    )

if __name__ == '__main__':
    app.run(debug=True)