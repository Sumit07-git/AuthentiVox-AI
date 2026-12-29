import os
import sys
import logging
import time
import uuid
import traceback
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    stream=sys.stdout,
    force=True
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY') or os.urandom(32)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['ALLOWED_EXTENSIONS'] = {'wav', 'mp3', 'flac', 'ogg'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

predictor = None
predictor_error = None


try:
    from utils.hybrid_predictor import HybridPredictor
    predictor = HybridPredictor()
except Exception as e:
    logger.exception("Failed to load models")
    predictor_error = "Models could not be loaded"


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def get_audio_duration(filepath):
    try:
        import librosa
        y, sr = librosa.load(filepath, sr=None, duration=None)
        return librosa.get_duration(y=y, sr=sr)
    except Exception as e:
        logger.error(f"Duration error: {e}")
        return None


def remove_old_spectrograms(max_age=3600):
    folder = app.config['UPLOAD_FOLDER']
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        try:
            if time.time() - os.path.getmtime(path) > max_age:
                os.remove(path)
        except OSError:
            pass


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload')
def upload_page():
    return render_template('upload.html')


@app.route('/history')
def history_page():
    return render_template('history.html')


@app.route('/api/health')
def health_check():
    try:
        status = {
            'status': 'healthy' if predictor else 'unhealthy',
            'models_loaded': {
                'predictor': predictor is not None,
                'ml_model': predictor is not None and predictor.ml_model is not None,
                'dl_model': predictor is not None and predictor.dl_model is not None
            },
            'error': predictor_error
        }
        return jsonify(status), 200
    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/upload', methods=['POST', 'OPTIONS'])
def upload_file():
    if request.method == 'OPTIONS':
        return '', 204

    try:
        logger.info("Upload request received")

        if predictor is None:
            return jsonify({
                'success': False,
                'error': 'AI models not available. Please try again.'
            }), 503

        if 'audio_file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400

        file = request.files['audio_file']

        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': f'Invalid format. Allowed: {", ".join(app.config["ALLOWED_EXTENSIONS"])}'
            }), 400

        logger.info(f"Processing: {file.filename}")

        remove_old_spectrograms()
        filename = secure_filename(file.filename)
        ext = file.filename.rsplit('.', 1)[1].lower()
        uid = uuid.uuid4().hex
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'{uid}.{ext}')
        file.save(filepath)

        try:
            duration = get_audio_duration(filepath)
            if duration is None:
                return jsonify({'success': False, 'error': 'Invalid audio file'}), 400
            if duration > 60:
                return jsonify({'success': False, 'error': 'Audio too long. Max 60 seconds.'}), 400

            result = predictor.predict(filepath)
            if result is None:
                return jsonify({'success': False, 'error': 'Audio is silent or too short.'}), 400

            spectrogram_path = make_spectrogram(filepath, uid)
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)

        real = result['is_real']
        pct = lambda p: None if p is None else round(max(p, 1 - p) * 100, 2)
        label = lambda p: None if p is None else int(p > 0.5)
        logger.info("Result: %s ML=%s DL=%s method=%s", 'REAL' if real else 'FAKE',
                    result['ml'], result['dl'], result['method'])
        return jsonify({
            'success': True,
            'filename': filename,
            'duration': round(duration, 2),
            'prediction': 'REAL' if real else 'FAKE',
            'is_fake': not real,
            'confidence_score': round((result['hybrid'] if real else 1 - result['hybrid']) * 100, 2),
            'spectrogram_path': spectrogram_path,
            'debug': {
                'ml_prediction': label(result['ml']),
                'ml_confidence': pct(result['ml']),
                'dl_prediction': label(result['dl']),
                'dl_confidence': pct(result['dl']),
                'method': result['method']
            }
        }), 200

    except Exception:
        logger.exception("Upload error")
        return jsonify({'success': False, 'error': 'Analysis failed'}), 500


def make_spectrogram(filepath, uid):
    try:
        import librosa
        import librosa.display
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        import numpy as np

        y, sr = librosa.load(filepath, sr=22050, duration=30)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        fig = Figure(figsize=(12, 4))
        ax = fig.add_axes([0, 0, 1, 1])
        librosa.display.specshow(librosa.power_to_db(mel, ref=np.max), sr=sr, cmap='viridis', ax=ax)
        ax.axis('off')
        fig.savefig(os.path.join(app.config['UPLOAD_FOLDER'], f'spec_{uid}.png'), dpi=100)
        return f'/static/uploads/spec_{uid}.png'
    except Exception:
        logger.exception("Spectrogram failed")
        return None


@app.errorhandler(413)
def too_large(e):
    return jsonify({'success': False, 'error': 'File too large. Max 16MB.'}), 413


@app.errorhandler(404)
def not_found(e):
    return render_template('index.html'), 404


@app.errorhandler(500)
def internal_error(e):
    logger.error(f"500 error: {e}")
    return jsonify({'success': False, 'error': 'Internal server error'}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7860))
    logger.info(f"Starting server on port {port}...")
    app.run(debug=False, host='0.0.0.0', port=port)