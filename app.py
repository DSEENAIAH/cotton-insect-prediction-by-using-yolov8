from flask import Flask, request, render_template, jsonify
from ultralytics import YOLO
from PIL import Image, ImageDraw
import io
import os
import numpy as np
import base64
import json
import logging
import sys
import torch
import torchvision.transforms as transforms
from torchvision import models
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
MAX_FILE_SIZE = int(os.environ.get('MAX_FILE_SIZE', 10 * 1024 * 1024))
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp'}
MODEL_PATH = os.environ.get('MODEL_PATH', 'sigmoid.pt')
CONFIDENCE_THRESHOLD = 0.35  # Minimum confidence for YOLO predictions
FALLBACK_TRIGGER_ON_EMPTY_ONLY = True  # Run fallback only when YOLO finds no detections
TENTATIVE_CONFIDENCE_THRESHOLD = 0.45
TENTATIVE_AREA_RATIO = 0.02
POTENTIALLY_UNCERTAIN_SPECIES = {
    'bollworm', 'stinkbug_mx', 'stinkbug_mc', 'stinkbug_lv', 'stinkbug_hsy', 'stinkbug_ccc', 'stinkbug_zh'
}

COTTON_PEST_MODEL_ID = os.environ.get(
    'COTTON_PEST_MODEL_ID',
    'ashishp-wiai/vit-base-patch16-224-in21k-finetuned-CottonPestClassification_v3a_os'
)
FALLBACK_SPECIES_MAP = {
    'aphids': 'aphids',
    'whitefly': 'whitefly',
    'none': None,
}

# Fallback keyword mapping: ImageNet labels -> known cotton insect species
COTTON_SPECIES_KEYWORDS = {
    'bollworm': ['caterpillar', 'worm', 'moth', 'larva'],
    'stinkbug_ccc': ['stinkbug', 'shield bug', 'leaf bug', 'bug'],
    'bee': ['bee', 'honeybee'],
    'syrphid': ['fly', 'hoverfly'],
    'ladybug_dy': ['ladybug', 'ladybird', 'beetle'],
    'lacewing': ['lacewing', 'butterfly'],
}

INSECT_PRESENCE_KEYWORDS = ['bug', 'bee', 'fly', 'beetle', 'moth', 'worm', 'insect', 'hopper']

# Load YOLO model
try:
    logger.info(f"Loading YOLO model from {MODEL_PATH}...")
    yolo_model = YOLO(MODEL_PATH)
    logger.info("YOLO model loaded successfully!")
except Exception as e:
    logger.error(f"Failed to load YOLO model: {e}")
    yolo_model = None

# Load fallback model (EfficientNet)
cotton_fallback_model = None
cotton_fallback_processor = None
cotton_fallback_labels = []
try:
    logger.info(f"Loading cotton pest fallback model from {COTTON_PEST_MODEL_ID}...")
    cotton_fallback_processor = AutoImageProcessor.from_pretrained(COTTON_PEST_MODEL_ID, use_fast=True)
    cotton_fallback_model = AutoModelForImageClassification.from_pretrained(COTTON_PEST_MODEL_ID)
    cotton_fallback_model.eval()
    cotton_fallback_labels = [cotton_fallback_model.config.id2label[i] for i in sorted(cotton_fallback_model.config.id2label.keys())]
    logger.info(f"Cotton pest fallback model loaded successfully with labels: {cotton_fallback_labels}")
except Exception as e:
    logger.warning(f"Failed to load cotton pest fallback model: {e}")

# Generic backup fallback model
generic_fallback_model = None
generic_fallback_categories = []
try:
    logger.info("Loading generic backup fallback model (EfficientNet)...")
    fallback_weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    generic_fallback_model = models.efficientnet_b0(weights=fallback_weights)
    generic_fallback_model.eval()
    generic_fallback_categories = fallback_weights.meta.get('categories', [])
    logger.info("Generic backup fallback model loaded successfully!")
except Exception as e:
    logger.warning(f"Failed to load generic backup fallback model: {e}")

# Image transform for fallback model
fallback_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load species info
SPECIES_INFO = {}
try:
    with open('species_info.json', 'r', encoding='utf-8') as f:
        SPECIES_INFO = json.load(f)
    logger.info(f"Loaded info for {len(SPECIES_INFO)} species")
except FileNotFoundError:
    logger.warning("species_info.json not found")
except json.JSONDecodeError as e:
    logger.error(f"Invalid JSON in species_info.json: {e}")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image(file_stream):
    try:
        img = Image.open(file_stream)
        img.verify()
        file_stream.seek(0)
        return True
    except Exception:
        return False


def get_species_info(species_key):
    return SPECIES_INFO.get(species_key, {})


def get_species_display_name(species_key):
    info = get_species_info(species_key)
    if info.get('common_name'):
        return info['common_name']
    return species_key.replace('_', ' ').title()


def get_cotton_fallback_prediction(img):
    """Use a cotton-pest-specific classifier to identify aphids, whitefly, or no pest."""
    if cotton_fallback_model is None or cotton_fallback_processor is None:
        return None, 0, [], 'cotton-model-unavailable'

    try:
        if img.mode != 'RGB':
            img = img.convert('RGB')

        inputs = cotton_fallback_processor(images=img, return_tensors='pt')

        with torch.no_grad():
            outputs = cotton_fallback_model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits[0], dim=0)

        top_prob, top_index = torch.max(probabilities, dim=0)
        label = cotton_fallback_model.config.id2label[int(top_index.item())]
        confidence = float(top_prob.item())
        mapped_species = FALLBACK_SPECIES_MAP.get(label.lower(), label.lower())

        evidence = []
        for idx in torch.topk(probabilities, k=min(3, probabilities.shape[0])).indices.tolist():
            evidence.append({
                'label': cotton_fallback_model.config.id2label[int(idx)],
                'confidence': round(float(probabilities[int(idx)].item()), 4)
            })

        if mapped_species and confidence >= 0.35:
            logger.info(f"Cotton fallback detected: {label} -> {mapped_species} ({confidence:.1%})")
            return mapped_species, confidence, evidence, 'cotton-pest-classifier'

        return None, confidence, evidence, 'cotton-pest-classifier'
    except Exception as e:
        logger.error(f"Cotton fallback prediction error: {e}")
        return None, 0, [], 'cotton-pest-classifier-error'


def get_generic_fallback_prediction(img):
    """Use EfficientNet as a final backup when the cotton classifier is unavailable."""
    if generic_fallback_model is None:
        return None, 0, [], 'generic-model-unavailable'
    
    try:
        # Prepare image
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        input_tensor = fallback_transform(img).unsqueeze(0)
        
        # Get prediction
        with torch.no_grad():
            output = generic_fallback_model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)

        top_k = min(12, probabilities.shape[0])
        top_probs, top_indices = torch.topk(probabilities, k=top_k)

        species_scores = {}
        evidence = []
        insect_presence_score = 0.0

        for rank in range(top_k):
            idx = int(top_indices[rank].item())
            prob = float(top_probs[rank].item())
            label = generic_fallback_categories[idx] if idx < len(generic_fallback_categories) else f'class_{idx}'
            label_l = label.lower()
            evidence.append({'label': label, 'confidence': round(prob, 4)})

            if any(k in label_l for k in INSECT_PRESENCE_KEYWORDS):
                insect_presence_score += prob

            for species, keywords in COTTON_SPECIES_KEYWORDS.items():
                if any(k in label_l for k in keywords):
                    species_scores[species] = species_scores.get(species, 0.0) + prob

        if not species_scores:
            return None, 0, evidence[:5]

        best_species, best_score = max(species_scores.items(), key=lambda x: x[1])
        confidence = best_score * (1.0 + min(insect_presence_score, 0.35))

        if confidence >= 0.10:
            logger.info(f"Generic fallback detected: {best_species} ({confidence:.1%})")
            return best_species, min(confidence, 0.99), evidence[:5], 'generic-imagenet-fallback'

        return None, 0, evidence[:5], 'generic-imagenet-fallback'
        
    except Exception as e:
        logger.error(f"Generic fallback prediction error: {e}")
        return None, 0, [], 'generic-imagenet-fallback-error'


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy' if yolo_model is not None else 'degraded',
        'yolo_model': yolo_model is not None,
        'cotton_fallback_model': cotton_fallback_model is not None,
        'generic_fallback_model': generic_fallback_model is not None,
        'species_count': len(SPECIES_INFO)
    })


@app.route('/', methods=['GET', 'POST'])
def upload_image():
    if request.method == 'POST':
        if yolo_model is None:
            return jsonify({'error': 'Model not available'}), 500
        
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'}), 400
        
        file.seek(0, 2)
        file_size = file.tell()
        file.seek(0)
        
        if file_size > MAX_FILE_SIZE:
            return jsonify({'error': f'File too large. Maximum: {MAX_FILE_SIZE // (1024*1024)}MB'}), 400
        
        if not validate_image(file.stream):
            return jsonify({'error': 'Invalid or corrupted image file'}), 400
        
        try:
            img = Image.open(file.stream)
            original_img = img.copy()  # Keep original for fallback
            
            if img.mode not in ('RGB', 'L'):
                img = img.convert('RGB')
            
            if max(img.size) > 1024:
                img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            elif max(img.size) < 416:
                ratio = 416 / max(img.size)
                new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            
            logger.info(f"Processing image of size {img.size}")
            
            # Stage 1: YOLO Detection
            results = yolo_model(img, conf=CONFIDENCE_THRESHOLD, iou=0.45, verbose=False)
            result = results[0]
            
            counts = {}
            tentative_counts = {}
            boxes_data = []
            confidence_by_species = {}
            use_fallback = False
            fallback_reason = None
            
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                names = result.names
                
                for i in range(len(boxes)):
                    conf = confs[i]
                    name = names[int(classes[i])]
                    box = boxes[i]
                    box_width = max(float(box[2] - box[0]), 0.0)
                    box_height = max(float(box[3] - box[1]), 0.0)
                    image_area = float(img.size[0] * img.size[1]) if img.size[0] and img.size[1] else 1.0
                    area_ratio = (box_width * box_height) / image_area
                    is_tentative = bool(
                        name in POTENTIALLY_UNCERTAIN_SPECIES
                        and conf < TENTATIVE_CONFIDENCE_THRESHOLD
                        and area_ratio < TENTATIVE_AREA_RATIO
                    )

                    boxes_data.append({
                        'box': box,
                        'name': name,
                        'display_name': get_species_display_name(name),
                        'conf': conf,
                        'source': 'yolo',
                        'area_ratio': area_ratio,
                        'tentative': is_tentative
                    })
                    if is_tentative:
                        tentative_counts[name] = tentative_counts.get(name, 0) + 1
                    else:
                        counts[name] = counts.get(name, 0) + 1
                    confidence_by_species.setdefault(name, []).append(float(conf))
                
                logger.info(f"YOLO detected: {counts}")
            else:
                use_fallback = True
                fallback_reason = "No detection by primary model"

            if not FALLBACK_TRIGGER_ON_EMPTY_ONLY:
                use_fallback = True
            
            # Stage 2: Fallback Verification (if needed)
            fallback_result = None
            fallback_attempted = False
            if use_fallback and (cotton_fallback_model is not None or generic_fallback_model is not None):
                fallback_attempted = True
                logger.info(f"Using fallback model: {fallback_reason}")
                fallback_species, fallback_conf, fallback_evidence, fallback_source = get_cotton_fallback_prediction(
                    original_img if original_img.mode == 'RGB' else original_img.convert('RGB')
                )

                if fallback_species is None and cotton_fallback_model is None:
                    fallback_species, fallback_conf, fallback_evidence, fallback_source = get_generic_fallback_prediction(
                        original_img if original_img.mode == 'RGB' else original_img.convert('RGB')
                    )
                
                if fallback_species:
                    fallback_result = {
                        'species': fallback_species,
                        'confidence': fallback_conf,
                        'reason': fallback_reason,
                        'evidence': fallback_evidence,
                        'source': fallback_source
                    }

                # If no YOLO detection but fallback found something
                if not counts and fallback_species and fallback_conf > 0.10:
                    counts[fallback_species] = 1
                    confidence_by_species[fallback_species] = [float(fallback_conf)]
                    logger.info(f"Fallback detection added: {fallback_species}")
            
            # Draw boxes on image
            draw = ImageDraw.Draw(img)
            for box_info in boxes_data:
                box = box_info['box']
                name = box_info['name']
                display_name = box_info.get('display_name', name)
                conf = box_info['conf']
                tentative = box_info.get('tentative', False)
                
                # Use different color for corrected predictions
                color = '#f59e0b' if tentative else ('green' if fallback_result and name == fallback_result.get('species') else 'red')
                
                draw.rectangle(box.tolist(), outline=color, width=3)
                label = f"{display_name} ({conf:.0%}{' tentative' if tentative else ''})"
                text_bbox = draw.textbbox((box[0], box[1]), label)
                draw.rectangle([text_bbox[0]-2, text_bbox[1]-2, text_bbox[2]+2, text_bbox[3]+2], fill=color)
                draw.text((box[0], box[1]), label, fill='white')
            
            # Convert to base64
            img_io = io.BytesIO()
            img.convert('RGB').save(img_io, 'JPEG', quality=90)
            img_base64 = base64.b64encode(img_io.getvalue()).decode('utf-8')
            
            # Build response
            predictions = []
            for name, count in counts.items():
                info = get_species_info(name)
                conf_values = confidence_by_species.get(name, [0])
                avg_confidence = float(sum(conf_values) / len(conf_values)) if conf_values else 0.0
                source = 'fallback' if (fallback_result and name == fallback_result['species'] and not boxes_data) else 'yolo'
                predictions.append({
                    'species': name,
                    'display_name': info.get('common_name', get_species_display_name(name)),
                    'scientific_name': info.get('scientific_name', ''),
                    'count': int(count),
                    'confidence': round(avg_confidence, 4),
                    'source': source,
                    'is_fallback': source == 'fallback',
                    'status': 'confirmed'
                })

            for name, count in tentative_counts.items():
                info = get_species_info(name)
                conf_values = confidence_by_species.get(name, [0])
                avg_confidence = float(sum(conf_values) / len(conf_values)) if conf_values else 0.0
                predictions.append({
                    'species': name,
                    'display_name': info.get('common_name', get_species_display_name(name)),
                    'scientific_name': info.get('scientific_name', ''),
                    'count': int(count),
                    'confidence': round(avg_confidence, 4),
                    'source': 'yolo',
                    'is_fallback': False,
                    'status': 'tentative'
                })

            response = {
                'count': counts,
                'tentative_count': tentative_counts,
                'names': list(counts.keys()),
                'tentative_names': list(tentative_counts.keys()),
                'details': {name: get_species_info(name) for name in counts.keys()},
                'tentative_details': {name: get_species_info(name) for name in tentative_counts.keys()},
                'display_names': {name: get_species_display_name(name) for name in counts.keys()},
                'tentative_display_names': {name: get_species_display_name(name) for name in tentative_counts.keys()},
                'image': img_base64,
                'warning': None,
                'predictions': predictions,
                'model_summary': {
                    'primary_model': 'YOLO',
                    'fallback_model': COTTON_PEST_MODEL_ID if cotton_fallback_model else 'EfficientNet-B0 (ImageNet)',
                    'fallback_attempted': fallback_attempted,
                    'fallback_used': fallback_result is not None,
                    'decision_path': (
                        'yolo_only' if not fallback_attempted
                        else ('yolo_empty_then_fallback_detected' if fallback_result else 'yolo_empty_then_fallback_no_match')
                    ),
                    'fallback_trigger_reason': fallback_reason,
                    'fallback_source': fallback_result.get('source') if fallback_result else None
                }
            }
            
            if not counts and not tentative_counts:
                response['warning'] = "No insects detected. Try uploading a clearer image."
            elif tentative_counts and not counts:
                response['warning'] = "Only tentative detections were found. Try a closer, sharper image."
            elif tentative_counts:
                response['warning'] = "Some detections are tentative. Verify with a closer image if possible."
            elif fallback_result:
                response['verification_note'] = f"Verified using secondary model ({fallback_result['reason']})"
                response['fallback_evidence'] = fallback_result.get('evidence', [])
            
            logger.info(f"Final detection: {counts}")
            return jsonify(response)
            
        except Exception as e:
            logger.exception(f"Error processing image: {e}")
            return jsonify({'error': f'Error processing image: {str(e)}'}), 500
    
    return render_template('index.html')


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'false').lower() == 'true'
    logger.info(f"Starting Insect Detection Server on port {port}")
    logger.info(f"YOLO model: {'Loaded' if yolo_model else 'Not loaded'}")
    logger.info(f"Cotton fallback model: {'Loaded' if cotton_fallback_model else 'Not loaded'}")
    logger.info(f"Generic fallback model: {'Loaded' if generic_fallback_model else 'Not loaded'}")
    app.run(debug=debug, host='0.0.0.0', port=port, threaded=True)
