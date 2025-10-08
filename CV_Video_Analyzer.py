"""
CV Video Analyzer - With OpenAI Whisper (Superior Accuracy)
Uses Whisper AI for much better transcription quality
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import cv2
import numpy as np
from pydub import AudioSegment
import librosa
import os
import json
from datetime import datetime
import tempfile
import subprocess
import time
import glob

# Import Whisper
try:
    import whisper
    WHISPER_AVAILABLE = True
    print("✅ Whisper AI available - using superior transcription")
except ImportError:
    WHISPER_AVAILABLE = False
    print("⚠️ Whisper not installed. Install with: pip install openai-whisper")

app = Flask(__name__)
CORS(app)

# Create necessary directories
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# Load models
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def find_ffmpeg():
    """Automatically find FFmpeg executable"""
    possible_paths = [
        r'C:\Program Files\Softdeluxe\Free Download Manager\ffmpeg.exe',
        'ffmpeg',
        os.path.expanduser(r'~\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_*\ffmpeg-*\bin\ffmpeg.exe'),
        r'C:\ProgramData\chocolatey\lib\ffmpeg\tools\ffmpeg\bin\ffmpeg.exe',
        r'C:\ffmpeg\bin\ffmpeg.exe',
        r'C:\Program Files\ffmpeg\bin\ffmpeg.exe',
        os.path.expanduser(r'~\ffmpeg\bin\ffmpeg.exe'),
    ]

    for path in possible_paths:
        if '*' in path:
            matches = glob.glob(path)
            if matches:
                for match in matches:
                    if os.path.isfile(match):
                        print(f"✅ Found FFmpeg at: {match}")
                        return match
        else:
            if path == 'ffmpeg':
                try:
                    subprocess.run([path, '-version'], capture_output=True, timeout=2)
                    print(f"✅ Found FFmpeg in PATH")
                    return path
                except:
                    continue
            elif os.path.isfile(path):
                print(f"✅ Found FFmpeg at: {path}")
                return path

    return None

# Find FFmpeg first
FFMPEG_PATH = find_ffmpeg()

# Load Whisper model (globally, only once)
WHISPER_MODEL = None
if WHISPER_AVAILABLE:
    print("Loading Whisper model (this may take a minute on first run)...")
    # Set FFmpeg path for Whisper if available
    if FFMPEG_PATH and FFMPEG_PATH != 'ffmpeg':
        os.environ['PATH'] = os.path.dirname(FFMPEG_PATH) + os.pathsep + os.environ.get('PATH', '')
        print(f"Added FFmpeg to PATH for Whisper: {os.path.dirname(FFMPEG_PATH)}")
    WHISPER_MODEL = whisper.load_model("base")  # Options: tiny, base, small, medium, large
    print("✅ Whisper model loaded!")

class VideoAnalyzer:
    def __init__(self):
        self.ffmpeg_path = FFMPEG_PATH
        self.whisper_model = WHISPER_MODEL

    def check_ffmpeg(self):
        """Check if FFmpeg is available"""
        if not self.ffmpeg_path:
            return False
        try:
            result = subprocess.run([self.ffmpeg_path, '-version'],
                                  capture_output=True, timeout=5)
            return result.returncode == 0
        except:
            return False

    def extract_audio(self, video_path):
        """Extract audio from video file using FFmpeg"""
        if not self.ffmpeg_path or not self.check_ffmpeg():
            raise Exception("❌ FFmpeg not found! Please install FFmpeg.")

        audio_path = video_path.replace('.mp4', '.wav')

        try:
            subprocess.run([
                self.ffmpeg_path, '-i', video_path,
                '-ab', '160k', '-ac', '1', '-ar', '16000',
                '-vn', audio_path, '-y'
            ], check=True, capture_output=True, text=True, timeout=60)

            if not os.path.exists(audio_path):
                raise Exception("Audio extraction failed")

            return audio_path
        except subprocess.CalledProcessError as e:
            raise Exception(f"FFmpeg extraction failed: {e.stderr}")

    def transcribe_with_whisper(self, audio_path):
        """Transcribe audio using Whisper AI with timestamps"""
        if not WHISPER_AVAILABLE or not self.whisper_model:
            raise Exception("Whisper not available. Install with: pip install openai-whisper")

        print("🎤 Transcribing with Whisper AI...")

        # Load audio using librosa instead of letting Whisper use FFmpeg
        import librosa
        audio_data, sr = librosa.load(audio_path, sr=16000)

        # Transcribe with word-level timestamps
        result = self.whisper_model.transcribe(
            audio_data,
            language='en',
            word_timestamps=True,
            verbose=False,
            fp16=False  # Use FP32 on CPU
        )

        print(f"✅ Whisper transcription complete!")
        print(f"Full text: {result['text']}")

        transcriptions = []

        # Process segments (Whisper automatically breaks into logical segments)
        for segment in result['segments']:
            text = segment['text'].strip()
            start_time = segment['start']
            end_time = segment['end']

            if not text:
                continue

            print(f"Segment [{start_time:.2f}s - {end_time:.2f}s]: {text}")

            # Load audio segment for emotion analysis
            audio = AudioSegment.from_wav(audio_path)
            start_ms = int(start_time * 1000)
            end_ms = int(end_time * 1000)
            audio_chunk = audio[start_ms:end_ms]

            # Analyze voice emotion
            emotion_data = self.analyze_voice_emotion(audio_chunk)

            # Evaluate speaking quality
            quality = self.evaluate_speaking_quality(text, emotion_data)

            transcriptions.append({
                'timestamp': round(start_time, 2),
                'duration': round(end_time - start_time, 2),
                'text': text,
                'voice_emotion': emotion_data['emotion'],
                'confidence': emotion_data['confidence'],
                'quality': quality,
                'pitch': emotion_data['pitch'],
                'energy': emotion_data['energy'],
                'whisper_confidence': 1.0 - segment.get('no_speech_prob', 0.0)
            })

        return transcriptions

    def analyze_voice_emotion(self, audio_segment):
        """Analyze emotion from voice characteristics"""
        temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        temp_path = temp_audio.name
        temp_audio.close()

        try:
            audio_segment.export(temp_path, format='wav')
            y, sr = librosa.load(temp_path, sr=16000)

            # Extract features
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0

            rms = librosa.feature.rms(y=y)[0]
            energy_mean = np.mean(rms)

            zcr = librosa.feature.zero_crossing_rate(y)[0]
            zcr_mean = np.mean(zcr)

            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

            # Enhanced emotion classification
            emotion = self.classify_emotion(pitch_mean, energy_mean, zcr_mean, tempo)
            confidence = self.calculate_confidence(pitch_mean, energy_mean)

            return {
                'emotion': emotion,
                'confidence': confidence,
                'pitch': float(pitch_mean),
                'energy': float(energy_mean),
                'tempo': float(tempo)
            }
        finally:
            try:
                time.sleep(0.1)
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
            except:
                pass

    def classify_emotion(self, pitch, energy, zcr, tempo):
        """Classify emotion based on voice features"""
        # Enhanced classification
        if pitch > 200 and energy > 0.06:
            return "excited"
        elif pitch > 180 and energy > 0.045:
            return "confident"
        elif pitch < 140 and energy < 0.025:
            return "sad"
        elif energy > 0.07 and tempo > 140:
            return "nervous"
        elif 150 <= pitch <= 180 and 0.03 <= energy <= 0.06:
            return "calm"
        else:
            return "neutral"

    def calculate_confidence(self, pitch, energy):
        """Calculate confidence score"""
        pitch_score = 1.0 if 150 <= pitch <= 200 else 0.6
        energy_score = 1.0 if 0.03 <= energy <= 0.08 else 0.6
        return round((pitch_score + energy_score) / 2, 2)

    def evaluate_speaking_quality(self, text, emotion_data):
        """Comprehensive speaking quality evaluation"""
        score = 100
        feedback = []

        word_count = len(text.split())

        # Length evaluation
        if word_count > 35:
            score -= 15
            feedback.append("⚠️ Sentence too long - break into shorter phrases")
        elif word_count < 3:
            score -= 10
            feedback.append("⚠️ Very brief - elaborate more")
        elif 8 <= word_count <= 25:
            score += 5
            feedback.append("✓ Good sentence length")

        # Confidence evaluation
        if emotion_data['confidence'] < 0.6:
            score -= 15
            feedback.append("⚠️ Low vocal confidence - speak with more authority")
        elif emotion_data['confidence'] >= 0.8:
            score += 5
            feedback.append("✓ Strong vocal confidence")

        # Emotion appropriateness
        emotion = emotion_data['emotion']
        if emotion in ['confident', 'calm']:
            score += 5
            feedback.append(f"✓ Good emotional tone: {emotion}")
        elif emotion == 'nervous':
            score -= 15
            feedback.append("⚠️ Nervousness detected - practice to build confidence")
        elif emotion == 'sad':
            score -= 10
            feedback.append("⚠️ Low energy - show more enthusiasm")
        elif emotion == 'excited':
            feedback.append("✓ Enthusiastic delivery")

        # Filler words detection
        fillers = ['um', 'uh', 'like', 'you know', 'basically', 'actually', 'literally', 'kind of', 'sort of']
        text_lower = text.lower()
        filler_count = sum(text_lower.count(f' {filler} ') for filler in fillers)

        if filler_count == 0:
            score += 5
            feedback.append("✓ No filler words - excellent")
        elif filler_count <= 2:
            score -= 5
            feedback.append(f"⚠️ {filler_count} filler word(s) - try to reduce")
        else:
            score -= (filler_count * 5)
            feedback.append(f"⚠️ Too many filler words ({filler_count}) - practice speaking smoothly")

        # Speaking pace
        tempo = emotion_data['tempo']
        if 90 <= tempo <= 140:
            feedback.append("✓ Good speaking pace")
        elif tempo > 150:
            score -= 8
            feedback.append("⚠️ Speaking too fast - slow down for clarity")
        elif tempo < 80:
            score -= 5
            feedback.append("⚠️ Speaking too slowly - pick up the pace")

        # Voice quality
        pitch = emotion_data['pitch']
        energy = emotion_data['energy']

        if 150 <= pitch <= 220 and 0.035 <= energy <= 0.08:
            score += 5
            feedback.append("✓ Strong, clear voice")
        elif pitch < 130 or energy < 0.025:
            score -= 10
            feedback.append("⚠️ Low voice energy - speak up")
        elif pitch > 250 or energy > 0.1:
            score -= 5
            feedback.append("⚠️ Voice too intense - speak more calmly")

        # Determine quality level
        if score >= 90:
            level = "excellent"
            icon = "🌟"
        elif score >= 75:
            level = "good"
            icon = "👍"
        elif score >= 60:
            level = "average"
            icon = "👌"
        else:
            level = "needs improvement"
            icon = "📚"

        return {
            'score': max(0, min(100, score)),
            'level': level,
            'icon': icon,
            'feedback': feedback if feedback else ["✓ Clear communication"]
        }

    def analyze_facial_emotions(self, video_path, transcriptions):
        """Analyze facial expressions from video"""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)

        for trans in transcriptions:
            timestamp = trans['timestamp']
            frame_number = int(timestamp * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()

            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)

                if len(faces) > 0:
                    trans['face_detected'] = True
                    trans['facial_emotion'] = 'neutral'
                else:
                    trans['face_detected'] = False
                    trans['facial_emotion'] = 'not_detected'

        cap.release()
        return transcriptions

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/analyze', methods=['POST'])
def analyze_video():
    """Main endpoint to analyze uploaded video"""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file uploaded'}), 400

    video_file = request.files['video']

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    video_filename = f"video_{timestamp}.mp4"
    video_path = os.path.join(UPLOAD_FOLDER, video_filename)
    audio_path = None

    try:
        video_file.save(video_path)
        time.sleep(0.1)

        analyzer = VideoAnalyzer()

        # Extract audio
        audio_path = analyzer.extract_audio(video_path)

        # Transcribe with Whisper
        transcriptions = analyzer.transcribe_with_whisper(audio_path)

        if not transcriptions:
            return jsonify({
                'error': 'No speech detected in video. Please ensure audio is clear and contains speech.'
            }), 400

        # Analyze facial emotions
        results = analyzer.analyze_facial_emotions(video_path, transcriptions)

        # Calculate overall statistics
        overall_stats = calculate_overall_stats(results)

        return jsonify({
            'success': True,
            'analysis': results,
            'overall': overall_stats,
            'timestamp': datetime.now().isoformat(),
            'transcription_method': 'whisper_ai'
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

    finally:
        def safe_delete(path, max_attempts=3):
            for attempt in range(max_attempts):
                try:
                    if os.path.exists(path):
                        time.sleep(0.1 * (attempt + 1))
                        os.unlink(path)
                        return True
                except:
                    if attempt == max_attempts - 1:
                        print(f"Warning: Could not delete {path}")
            return False

        if audio_path:
            safe_delete(audio_path)
        safe_delete(video_path)

def calculate_overall_stats(results):
    """Calculate overall performance statistics"""
    if not results:
        return {}

    avg_quality = np.mean([r['quality']['score'] for r in results])
    emotions = [r['voice_emotion'] for r in results]

    from collections import Counter
    emotion_counts = Counter(emotions)
    most_common_emotion = emotion_counts.most_common(1)[0][0]

    total_words = sum(len(r['text'].split()) for r in results)
    total_duration = sum(r.get('duration', 0) for r in results)
    words_per_minute = (total_words / total_duration) * 60 if total_duration > 0 else 0

    return {
        'average_quality_score': round(avg_quality, 1),
        'dominant_emotion': most_common_emotion,
        'total_sentences': len(results),
        'total_words': total_words,
        'total_duration': round(total_duration, 1),
        'words_per_minute': round(words_per_minute, 1),
        'face_detection_rate': round(sum(1 for r in results if r['face_detected']) / len(results) * 100, 1),
        'recommendation': get_recommendation(avg_quality, most_common_emotion),
        'emotion_distribution': dict(emotion_counts)
    }

def get_recommendation(avg_quality, emotion):
    """Provide recommendations based on analysis"""
    recommendations = []

    if avg_quality >= 85:
        recommendations.append("🌟 Excellent communication skills! Keep it up!")
    elif avg_quality >= 70:
        recommendations.append("👍 Good performance. Small improvements will make you outstanding.")
    elif avg_quality < 60:
        recommendations.append("📚 Practice regularly to improve your interview skills.")

    if emotion == 'nervous':
        recommendations.append("🧘 Practice deep breathing and relaxation before interviews.")
        recommendations.append("💪 Do mock interviews to build confidence.")
    elif emotion in ['sad', 'calm']:
        recommendations.append("⚡ Show more enthusiasm and energy in responses.")
    elif emotion == 'confident':
        recommendations.append("✨ Great confidence! Maintain this positive energy.")

    return recommendations if recommendations else ["Good performance overall"]

if __name__ == '__main__':
    print("="*70)
    print("  CV VIDEO ANALYZER SERVER - WITH WHISPER AI")
    print("="*70)

    if WHISPER_AVAILABLE:
        print("  ✅ Whisper AI: ENABLED (Superior transcription quality)")
    else:
        print("  ❌ Whisper AI: NOT INSTALLED")
        print("  Install with: pip install openai-whisper")

    if FFMPEG_PATH:
        print(f"  ✅ FFmpeg found at: {FFMPEG_PATH}")
    else:
        print("  ❌ FFmpeg NOT found!")

    print(f"  🌐 Server: http://127.0.0.1:5000")
    print(f"  📁 Upload folder: {os.path.abspath(UPLOAD_FOLDER)}")
    print("="*70)

    app.run(debug=True, port=5000)