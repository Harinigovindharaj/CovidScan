import os
import numpy as np
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image

# ── TensorFlow (optional – graceful fallback if not installed) ──────────────
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024   # 16 MB limit
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}
CLASS_NAMES = ['Normal', 'Viral Pneumonia', 'Covid']
CLASS_COLORS = ['#10b981', '#f59e0b', '#ef4444']   # green / amber / red
IMG_SIZE = (224, 224)

# ── Model loading ────────────────────────────────────────────────────────────
MODEL = None
MODEL_PATH = os.environ.get('MODEL_PATH', 'vgg16_covid.keras')

def load_model():
    global MODEL
    if not TF_AVAILABLE:
        print("TensorFlow not installed – running in demo mode.")
        return
    if not os.path.exists(MODEL_PATH):
        print(f"Model file '{MODEL_PATH}' not found – running in demo mode.")
        return
    try:
        MODEL = tf.keras.models.load_model(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB').resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def demo_prediction():
    """Return a random plausible prediction when no model is loaded."""
    probs = np.random.dirichlet(np.ones(3) * 2).tolist()
    predicted = int(np.argmax(probs))
    return {
        'predicted_class': CLASS_NAMES[predicted],
        'predicted_index': predicted,
        'confidence': round(float(probs[predicted]) * 100, 2),
        'probabilities': [
            {'class': CLASS_NAMES[i], 'prob': round(float(p) * 100, 2), 'color': CLASS_COLORS[i]}
            for i, p in enumerate(probs)
        ],
        'demo_mode': True
    }

# ── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use PNG, JPG, JPEG, BMP, or WEBP'}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    file.save(save_path)

    # Encode image as base64 to return preview
    with open(save_path, 'rb') as f:
        img_b64 = base64.b64encode(f.read()).decode('utf-8')
    ext = filename.rsplit('.', 1)[1].lower()
    mime = 'image/jpeg' if ext in ('jpg', 'jpeg') else f'image/{ext}'
    img_data_url = f'data:{mime};base64,{img_b64}'

    # Prediction
    if MODEL is not None:
        try:
            x = preprocess_image(save_path)
            probs = MODEL.predict(x, verbose=0)[0].tolist()
            predicted = int(np.argmax(probs))
            result = {
                'predicted_class': CLASS_NAMES[predicted],
                'predicted_index': predicted,
                'confidence': round(float(probs[predicted]) * 100, 2),
                'probabilities': [
                    {'class': CLASS_NAMES[i], 'prob': round(float(p) * 100, 2), 'color': CLASS_COLORS[i]}
                    for i, p in enumerate(probs)
                ],
                'demo_mode': False
            }
        except Exception as e:
            return jsonify({'error': f'Prediction error: {str(e)}'}), 500
    else:
        result = demo_prediction()

    result['image'] = img_data_url
    result['filename'] = filename
    return jsonify(result)

@app.route('/api/status')
def status():
    return jsonify({
        'model_loaded': MODEL is not None,
        'model_path': MODEL_PATH,
        'tf_available': TF_AVAILABLE,
        'classes': CLASS_NAMES
    })

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
