from flask import Flask, render_template, request, jsonify
from engine_fast import process_audio, initialize_models
import os
import traceback
import json
from datetime import datetime
import uuid

app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024  # 1GB max file size

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'm4a', 'flac', 'ogg'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    """Check if file has allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/")
def home():
    """Render home page"""
    return render_template("index.html")

@app.route("/api/initialize", methods=["POST"])
def initialize():
    """Initialize models"""
    try:
        initialize_models()
        return jsonify({"status": "success", "message": "Models initialized"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Analyze uploaded audio file"""
    try:
        # Validate file upload
        if "audio" not in request.files:
            return jsonify({"status": "error", "message": "No audio file provided"}), 400

        file = request.files["audio"]

        if file.filename == "":
            return jsonify({"status": "error", "message": "No file selected"}), 400

        if not allowed_file(file.filename):
            return jsonify({
                "status": "error",
                "message": f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400

        # Generate unique filename
        unique_id = str(uuid.uuid4())
        ext = file.filename.rsplit('.', 1)[1].lower()
        filename = f"{unique_id}.{ext}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)

        # Save file
        file.save(filepath)

        # Process audio
        result = process_audio(filepath)

        # Clean up uploaded file
        try:
            os.remove(filepath)
        except:
            pass

        if result.get("success"):
            return jsonify({
                "status": "success",
                "data": result
            })
        else:
            return jsonify({
                "status": "error",
                "message": result.get("error", "Unknown error occurred")
            }), 500

    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({"status": "ok", "service": "Speech Diagnostic Engine"})

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error"""
    return jsonify({
        "status": "error",
        "message": "File is too large. Maximum size is 1GB."
    }), 413

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        "status": "error",
        "message": "Endpoint not found"
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        "status": "error",
        "message": "Internal server error"
    }), 500

if __name__ == "__main__":
    import sys
    print("\n" + "="*60)
    print("🎙️  Speech Diagnostic Engine Started")
    print("="*60)
    print("📍 Access the application at:")
    print("   http://localhost:5000")
    print("   http://127.0.0.1:5000")
    print("="*60 + "\n")
    sys.stdout.flush()
    app.run(debug=True, host="0.0.0.0", port=5000)