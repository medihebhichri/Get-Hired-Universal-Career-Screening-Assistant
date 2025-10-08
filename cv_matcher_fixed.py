#!/usr/bin/env python3
"""
Professional CV Matcher with Advanced OCR - Fixed Version
Addresses async issues, PaddleOCR warnings, and improves error handling
"""

import os
import sys
import json
import logging
import asyncio
import time
import shutil
import threading
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import pickle
import re
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import hashlib
import argparse
import warnings

# Suppress specific warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# OCR Dependencies with fallbacks
OCR_ENGINES = {
    'paddleocr': False,
    'easyocr': False,
    'trocr': False,
    'tesseract': False
}

# PaddleOCR - Best overall performance
try:
    from paddleocr import PaddleOCR

    OCR_ENGINES['paddleocr'] = True
    print("✓ PaddleOCR available")
except ImportError:
    print("⚠ PaddleOCR not available - install: pip install paddleocr")

# EasyOCR - Good balance and multilingual
try:
    import easyocr

    OCR_ENGINES['easyocr'] = True
    print("✓ EasyOCR available")
except ImportError:
    print("⚠ EasyOCR not available - install: pip install easyocr")

# TrOCR - Best for handwritten text
try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from PIL import Image

    OCR_ENGINES['trocr'] = True
    print("✓ TrOCR available")
except ImportError:
    print("⚠ TrOCR not available - install: pip install transformers pillow torch")

# Tesseract - Fallback
try:
    import pytesseract

    OCR_ENGINES['tesseract'] = True
    print("✓ Tesseract available")
except ImportError:
    print("⚠ Tesseract not available - install: pip install pytesseract")

# Document processing
try:
    import PyPDF2
    import fitz  # PyMuPDF - better for complex PDFs

    PDF_AVAILABLE = True
    print("✓ PDF processing available")
except ImportError:
    print("⚠ Install PDF support: pip install PyPDF2 PyMuPDF")
    PDF_AVAILABLE = False

try:
    import docx

    DOCX_AVAILABLE = True
    print("✓ DOCX processing available")
except ImportError:
    print("⚠ Install DOCX support: pip install python-docx")
    DOCX_AVAILABLE = False

# AI/ML for better matching
try:
    from sentence_transformers import SentenceTransformer

    EMBEDDINGS_AVAILABLE = True
    print("✓ Semantic matching available")
except ImportError:
    print("⚠ Install semantic matching: pip install sentence-transformers")
    EMBEDDINGS_AVAILABLE = False

# Image processing
try:
    from PIL import Image
    import cv2

    IMAGE_PROCESSING = True
    print("✓ Image processing available")
except ImportError:
    print("⚠ Install image processing: pip install Pillow opencv-python")
    IMAGE_PROCESSING = False

# Watchdog for file monitoring
try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler

    MONITORING_AVAILABLE = True
    print("✓ File monitoring available")
except ImportError:
    print("⚠ Install file monitoring: pip install watchdog")
    MONITORING_AVAILABLE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cv_matcher.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class CVCandidate:
    """Represents a CV candidate with analysis results"""
    name: str
    file_path: str
    email: str = ""
    phone: str = ""
    experience_years: float = 0.0
    skills: List[str] = None
    education: str = ""

    # Scoring
    overall_score: float = 0.0
    skills_score: float = 0.0
    experience_score: float = 0.0
    education_score: float = 0.0

    # Analysis metadata
    ocr_engine: str = ""
    processing_time: float = 0.0
    confidence: float = 0.0

    def __post_init__(self):
        if self.skills is None:
            self.skills = []


@dataclass
class JobDescription:
    """Represents a job description"""
    title: str
    file_path: str
    required_skills: List[str] = None
    experience_required: float = 0.0
    education_required: str = ""
    description: str = ""

    def __post_init__(self):
        if self.required_skills is None:
            self.required_skills = []


class AdvancedOCREngine:
    """Advanced OCR engine with multiple backends"""

    def __init__(self):
        self.engines = {}
        self.initialize_engines()

    def initialize_engines(self):
        """Initialize available OCR engines"""
        if OCR_ENGINES['paddleocr']:
            try:
                # Try multiple PaddleOCR initialization approaches
                try:
                    # First try: Basic initialization
                    self.engines['paddleocr'] = PaddleOCR(lang='en')
                    logger.info("PaddleOCR initialized with basic config")
                except Exception as e1:
                    try:
                        # Second try: Minimal initialization
                        self.engines['paddleocr'] = PaddleOCR(use_angle_cls=True, lang='en')
                        logger.info("PaddleOCR initialized with angle classification")
                    except Exception as e2:
                        try:
                            # Third try: Ultra-minimal initialization
                            import paddleocr
                            self.engines['paddleocr'] = paddleocr.PaddleOCR()
                            logger.info("PaddleOCR initialized with default settings")
                        except Exception as e3:
                            logger.error(f"PaddleOCR initialization failed: Basic({e1}), Angle({e2}), Default({e3})")
                            # Skip PaddleOCR if all attempts fail
                            pass
            except Exception as e:
                logger.error(f"PaddleOCR module error: {e}")
                # Skip PaddleOCR completely if there are import issues

        if OCR_ENGINES['easyocr']:
            try:
                # Try GPU first, fallback to CPU
                try:
                    self.engines['easyocr'] = easyocr.Reader(['en'], gpu=True)
                    logger.info("EasyOCR initialized with GPU")
                except:
                    self.engines['easyocr'] = easyocr.Reader(['en'], gpu=False)
                    logger.info("EasyOCR initialized with CPU")
            except Exception as e:
                logger.error(f"EasyOCR initialization failed: {e}")

        if OCR_ENGINES['trocr']:
            try:
                # Suppress TrOCR warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.engines['trocr'] = {
                        'processor': TrOCRProcessor.from_pretrained(
                            'microsoft/trocr-base-printed',
                            use_fast=False
                        ),
                        'model': VisionEncoderDecoderModel.from_pretrained(
                            'microsoft/trocr-base-printed'
                        )
                    }
                logger.info("TrOCR initialized")
            except Exception as e:
                logger.error(f"TrOCR initialization failed: {e}")

        if OCR_ENGINES['tesseract']:
            try:
                # Test tesseract installation
                pytesseract.get_tesseract_version()
                self.engines['tesseract'] = pytesseract
                logger.info("Tesseract initialized")
            except Exception as e:
                logger.error(f"Tesseract initialization failed: {e}")

    def preprocess_image(self, image_path: str) -> Optional[str]:
        """Preprocess image for better OCR results"""
        if not IMAGE_PROCESSING:
            return image_path

        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                return image_path

            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Apply denoising
            denoised = cv2.fastNlMeansDenoising(gray)

            # Apply adaptive thresholding
            binary = cv2.adaptiveThreshold(
                denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )

            # Save preprocessed image
            preprocessed_path = image_path.replace('.', '_preprocessed.')
            cv2.imwrite(preprocessed_path, binary)

            return preprocessed_path

        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            return image_path

    def extract_text_paddleocr(self, image_path: str) -> Tuple[str, float]:
        """Extract text using PaddleOCR"""
        try:
            result = self.engines['paddleocr'].ocr(image_path, cls=True)

            text_lines = []
            confidence_scores = []

            if result and result[0]:
                for line in result[0]:
                    if line and len(line) >= 2:
                        text = line[1][0]
                        confidence = line[1][1]
                        text_lines.append(text)
                        confidence_scores.append(confidence)

            full_text = '\n'.join(text_lines)
            avg_confidence = np.mean(confidence_scores) if confidence_scores else 0.0

            return full_text, avg_confidence

        except Exception as e:
            logger.error(f"PaddleOCR extraction failed: {e}")
            return "", 0.0

    def extract_text_easyocr(self, image_path: str) -> Tuple[str, float]:
        """Extract text using EasyOCR"""
        try:
            results = self.engines['easyocr'].readtext(image_path)

            text_lines = []
            confidence_scores = []

            for (bbox, text, confidence) in results:
                text_lines.append(text)
                confidence_scores.append(confidence)

            full_text = '\n'.join(text_lines)
            avg_confidence = np.mean(confidence_scores) if confidence_scores else 0.0

            return full_text, avg_confidence

        except Exception as e:
            logger.error(f"EasyOCR extraction failed: {e}")
            return "", 0.0

    def extract_text_trocr(self, image_path: str) -> Tuple[str, float]:
        """Extract text using TrOCR (best for handwritten text)"""
        try:
            image = Image.open(image_path).convert('RGB')
            processor = self.engines['trocr']['processor']
            model = self.engines['trocr']['model']

            pixel_values = processor(images=image, return_tensors="pt").pixel_values
            generated_ids = model.generate(pixel_values)
            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

            # TrOCR doesn't provide confidence scores directly
            confidence = 0.8  # Assume good confidence for TrOCR

            return generated_text, confidence

        except Exception as e:
            logger.error(f"TrOCR extraction failed: {e}")
            return "", 0.0

    def extract_text_tesseract(self, image_path: str) -> Tuple[str, float]:
        """Extract text using Tesseract (fallback)"""
        try:
            text = pytesseract.image_to_string(Image.open(image_path))
            # Tesseract doesn't provide easy confidence access
            confidence = 0.7  # Assume moderate confidence

            return text, confidence

        except Exception as e:
            logger.error(f"Tesseract extraction failed: {e}")
            return "", 0.0

    def extract_text(self, image_path: str, engine: str = 'auto') -> Tuple[str, float, str]:
        """Extract text using specified or best available engine"""
        # Preprocess image
        processed_image = self.preprocess_image(image_path)

        # Choose engine with priority order based on reliability
        if engine == 'auto':
            # Priority order: EasyOCR (most reliable) -> TrOCR (best for handwritten) -> Tesseract (fallback) -> PaddleOCR (if working)
            if 'easyocr' in self.engines:
                engine = 'easyocr'
            elif 'trocr' in self.engines:
                engine = 'trocr'
            elif 'tesseract' in self.engines:
                engine = 'tesseract'
            elif 'paddleocr' in self.engines:
                engine = 'paddleocr'
            else:
                return "", 0.0, "no_engine"

        # Extract text with fallback mechanism
        start_time = time.time()

        # Try the requested engine first
        text, confidence = self._try_extract_with_engine(processed_image, engine)

        # If the requested engine fails, try fallback engines
        if not text.strip() and engine != 'auto':
            logger.warning(f"{engine} failed, trying fallback engines...")
            fallback_engines = [e for e in ['easyocr', 'trocr', 'tesseract', 'paddleocr']
                                if e in self.engines and e != engine]

            for fallback_engine in fallback_engines:
                text, confidence = self._try_extract_with_engine(processed_image, fallback_engine)
                if text.strip():
                    engine = fallback_engine + "_fallback"
                    break

        processing_time = time.time() - start_time
        logger.info(f"OCR extraction took {processing_time:.2f}s using {engine}")

        # Clean up preprocessed image
        if processed_image != image_path and os.path.exists(processed_image):
            try:
                os.remove(processed_image)
            except:
                pass

        return text, confidence, engine

    def _try_extract_with_engine(self, image_path: str, engine: str) -> Tuple[str, float]:
        """Try to extract text with a specific engine"""
        try:
            if engine == 'paddleocr' and 'paddleocr' in self.engines:
                return self.extract_text_paddleocr(image_path)
            elif engine == 'easyocr' and 'easyocr' in self.engines:
                return self.extract_text_easyocr(image_path)
            elif engine == 'trocr' and 'trocr' in self.engines:
                return self.extract_text_trocr(image_path)
            elif engine == 'tesseract' and 'tesseract' in self.engines:
                return self.extract_text_tesseract(image_path)
            else:
                return "", 0.0
        except Exception as e:
            logger.error(f"Engine {engine} failed: {e}")
            return "", 0.0


class DocumentProcessor:
    """Enhanced document processor with OCR support"""

    def __init__(self):
        self.ocr_engine = AdvancedOCREngine()

    def convert_to_images(self, pdf_path: str) -> List[str]:
        """Convert PDF pages to images for OCR"""
        try:
            import fitz  # PyMuPDF

            doc = fitz.open(pdf_path)
            image_paths = []

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)

                # Render page to image
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better quality

                # Save as PNG
                image_path = f"{pdf_path}_page_{page_num}.png"
                pix.save(image_path)
                image_paths.append(image_path)

            doc.close()
            return image_paths

        except Exception as e:
            logger.error(f"PDF to image conversion failed: {e}")
            return []

    def extract_text_from_pdf(self, pdf_path: str) -> Tuple[str, float, str]:
        """Extract text from PDF with OCR fallback"""
        # First try to extract text directly
        try:
            if PDF_AVAILABLE:
                # Try PyMuPDF first (better for complex PDFs)
                try:
                    import fitz
                    doc = fitz.open(pdf_path)
                    text = ""
                    for page in doc:
                        text += page.get_text() + "\n"
                    doc.close()

                    if text.strip() and len(text.strip()) > 50:  # Ensure meaningful text
                        logger.info(f"Extracted text directly from PDF: {len(text)} chars")
                        return text, 1.0, "direct_pdf"
                except:
                    pass

                # Fallback to PyPDF2
                try:
                    with open(pdf_path, 'rb') as file:
                        reader = PyPDF2.PdfReader(file)
                        text = ""
                        for page in reader.pages:
                            text += page.extract_text() + "\n"

                        if text.strip() and len(text.strip()) > 50:
                            logger.info(f"Extracted text from PDF using PyPDF2: {len(text)} chars")
                            return text, 1.0, "direct_pdf"
                except:
                    pass
        except Exception as e:
            logger.warning(f"Direct PDF text extraction failed: {e}")

        # If direct extraction fails, use OCR
        logger.info("Using OCR for PDF text extraction")
        image_paths = self.convert_to_images(pdf_path)

        if not image_paths:
            return "", 0.0, "ocr_failed"

        all_text = []
        confidences = []
        engine_used = "unknown"

        for image_path in image_paths:
            text, confidence, engine = self.ocr_engine.extract_text(image_path)
            if text.strip():
                all_text.append(text)
                confidences.append(confidence)
                engine_used = engine

            # Clean up temporary image
            if os.path.exists(image_path):
                try:
                    os.remove(image_path)
                except:
                    pass

        combined_text = "\n".join(all_text)
        avg_confidence = np.mean(confidences) if confidences else 0.0

        return combined_text, avg_confidence, f"ocr_{engine_used}"

    def extract_text(self, file_path: str) -> Tuple[str, float, str]:
        """Extract text from various file formats"""
        if not os.path.exists(file_path):
            return f"Error: File not found - {file_path}", 0.0, "error"

        extension = Path(file_path).suffix.lower()

        try:
            if extension == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read(), 1.0, "direct_text"

            elif extension == '.pdf':
                return self.extract_text_from_pdf(file_path)

            elif extension == '.docx' and DOCX_AVAILABLE:
                doc = docx.Document(file_path)
                text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
                return text, 1.0, "direct_docx"

            elif extension in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']:
                return self.ocr_engine.extract_text(file_path)

            else:
                return f"Error: Unsupported format {extension}", 0.0, "error"

        except Exception as e:
            return f"Error extracting text: {e}", 0.0, "error"


class SmartSkillsExtractor:
    """Advanced skills extraction with ML"""

    def __init__(self):
        self.skills_database = self._load_skills_database()
        self.embedding_model = None

        if EMBEDDINGS_AVAILABLE:
            try:
                self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                logger.info("Semantic skills matching enabled")
            except Exception as e:
                logger.warning(f"Semantic model loading failed: {e}")

    def _load_skills_database(self) -> Dict[str, List[str]]:
        """Load comprehensive skills database"""
        return {
            'programming': [
                'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'go', 'rust',
                'php', 'ruby', 'swift', 'kotlin', 'scala', 'r', 'matlab', 'sql', 'c',
                'perl', 'bash', 'shell', 'powershell', 'assembly'
            ],
            'web_development': [
                'html', 'css', 'react', 'angular', 'vue', 'node.js', 'express', 'django',
                'flask', 'spring', 'laravel', 'rails', 'asp.net', 'bootstrap', 'jquery',
                'webpack', 'babel', 'sass', 'less', 'tailwind', 'next.js', 'nuxt.js'
            ],
            'data_science': [
                'machine learning', 'deep learning', 'data science', 'data analysis',
                'statistics', 'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch',
                'keras', 'matplotlib', 'seaborn', 'tableau', 'power bi', 'spark',
                'hadoop', 'airflow', 'jupyter', 'anaconda', 'data mining', 'nlp',
                'computer vision', 'neural networks', 'artificial intelligence'
            ],
            'cloud_devops': [
                'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'gitlab ci',
                'terraform', 'ansible', 'chef', 'puppet', 'nagios', 'prometheus', 'grafana',
                'ci/cd', 'devops', 'microservices', 'serverless', 'lambda', 'ecs', 'eks'
            ],
            'databases': [
                'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'cassandra',
                'oracle', 'sql server', 'sqlite', 'dynamodb', 'neo4j', 'couchdb',
                'mariadb', 'influxdb', 'snowflake', 'bigquery', 'redshift'
            ],
            'mobile': [
                'ios', 'android', 'react native', 'flutter', 'xamarin', 'ionic',
                'swift', 'objective-c', 'kotlin', 'java', 'dart', 'cordova'
            ],
            'tools': [
                'git', 'svn', 'jira', 'confluence', 'slack', 'trello', 'asana',
                'photoshop', 'figma', 'sketch', 'adobe', 'microsoft office',
                'visual studio', 'intellij', 'eclipse', 'vim', 'emacs'
            ],
            'frameworks': [
                'spring boot', 'hibernate', 'struts', 'play framework',
                'django rest framework', 'fastapi', 'express.js', 'koa',
                'ruby on rails', 'sinatra', 'laravel', 'symfony', 'codeigniter'
            ],
            'testing': [
                'junit', 'testng', 'pytest', 'jest', 'mocha', 'selenium',
                'cypress', 'postman', 'unit testing', 'integration testing',
                'test automation', 'tdd', 'bdd'
            ]
        }

    def extract_skills(self, text: str) -> List[str]:
        """Extract skills from text using multiple methods"""
        text_lower = text.lower()
        found_skills = []

        # Method 1: Direct matching with variations
        for category, skills in self.skills_database.items():
            for skill in skills:
                # Direct match
                if skill in text_lower:
                    found_skills.append(skill)

                # Check for variations (e.g., "JavaScript" vs "JS")
                if skill == 'javascript' and ('js' in text_lower or 'ecmascript' in text_lower):
                    found_skills.append(skill)
                elif skill == 'python' and ('py' in text_lower):
                    found_skills.append(skill)
                elif skill == 'postgresql' and ('postgres' in text_lower):
                    found_skills.append(skill)

        # Method 2: Pattern-based extraction for common formats
        # Look for "Experience with X" or "Skilled in X" patterns
        patterns = [
            r'experience\s+(?:with|in)\s+([a-zA-Z+#\.]+)',
            r'skilled\s+(?:with|in)\s+([a-zA-Z+#\.]+)',
            r'proficient\s+(?:with|in)\s+([a-zA-Z+#\.]+)',
            r'knowledge\s+(?:of|in)\s+([a-zA-Z+#\.]+)',
            r'expertise\s+(?:with|in)\s+([a-zA-Z+#\.]+)',
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text_lower)
            for match in matches:
                # Check if this matches any known skill
                for category_skills in self.skills_database.values():
                    if match.lower() in [s.lower() for s in category_skills]:
                        found_skills.append(match.lower())

        # Method 3: Semantic matching (if available)
        if self.embedding_model:
            semantic_skills = self._semantic_skill_extraction(text)
            found_skills.extend(semantic_skills)

        # Remove duplicates and return
        return list(set(found_skills))

    def _semantic_skill_extraction(self, text: str) -> List[str]:
        """Use semantic similarity to find skills"""
        try:
            # Extract potential skill mentions using context
            skill_contexts = []

            # Look for sentences with skill-related keywords
            sentences = text.split('.')
            for sentence in sentences:
                if any(keyword in sentence.lower() for keyword in
                       ['experience', 'skilled', 'proficient', 'knowledge', 'expertise',
                        'familiar', 'worked with', 'using', 'programming', 'development']):
                    skill_contexts.append(sentence.strip())

            # If we have semantic model, do similarity matching
            if len(skill_contexts) > 0:
                all_skills = []
                for skills_list in self.skills_database.values():
                    all_skills.extend(skills_list)

                # This is a simplified semantic approach
                # In production, you'd want more sophisticated NER and similarity matching
                found_semantic_skills = []
                for context in skill_contexts[:3]:  # Limit to avoid noise
                    words = context.lower().split()
                    for word in words:
                        if len(word) > 3 and word.isalpha():
                            # Check if word is similar to any known skill
                            for skill in all_skills:
                                if word in skill or skill in word:
                                    found_semantic_skills.append(skill)

                return found_semantic_skills[:5]  # Limit to avoid noise

            return []

        except Exception as e:
            logger.error(f"Semantic skill extraction failed: {e}")
            return []


class CVAnalyzer:
    """Advanced CV analysis engine"""

    def __init__(self):
        self.doc_processor = DocumentProcessor()
        self.skills_extractor = SmartSkillsExtractor()

    def extract_candidate_info(self, text: str) -> Dict[str, Any]:
        """Extract structured information from CV text"""
        info = {
            'name': self._extract_name(text),
            'email': self._extract_email(text),
            'phone': self._extract_phone(text),
            'experience_years': self._extract_experience(text),
            'education': self._extract_education(text),
            'skills': self.skills_extractor.extract_skills(text)
        }
        return info

    def _extract_name(self, text: str) -> str:
        """Extract candidate name"""
        lines = text.split('\n')[:10]  # Check first 10 lines

        for line in lines:
            line = line.strip()
            # Look for name-like patterns
            if 2 <= len(line.split()) <= 4 and len(line) < 50:
                # Check if it looks like a name
                if not any(char in line for char in '@.()[]{}0-9'):
                    alpha_ratio = sum(c.isalpha() or c.isspace() for c in line) / len(line)
                    if alpha_ratio > 0.8:
                        return line

        return "Unknown Candidate"

    def _extract_email(self, text: str) -> str:
        """Extract email address"""
        pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        matches = re.findall(pattern, text)
        return matches[0] if matches else ""

    def _extract_phone(self, text: str) -> str:
        """Extract phone number"""
        patterns = [
            r'[\+]?[1-9][0-9\s\-\(\)\.]{7,15}',
            r'\(\d{3}\)\s*\d{3}-\d{4}',
            r'\d{3}-\d{3}-\d{4}'
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text)
            if matches:
                return matches[0]

        return ""

    def _extract_experience(self, text: str) -> float:
        """Extract years of experience"""
        patterns = [
            r'(\d+)\s*(?:\+)?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)',
            r'(\d+)\s*(?:\+)?\s*(?:years?|yrs?)',
            r'(\d+)\s*(?:\+)?\s*(?:year|yr)\s*(?:of\s+)?(?:experience|exp)'
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text.lower())
            if matches:
                return float(max(matches))

        return 0.0

    def _extract_education(self, text: str) -> str:
        """Extract education information"""
        education_keywords = [
            'bachelor', 'master', 'phd', 'doctorate', 'degree',
            'university', 'college', 'institute', 'school',
            'computer science', 'engineering', 'mathematics'
        ]

        lines = text.lower().split('\n')
        education_lines = []

        for line in lines:
            if any(keyword in line for keyword in education_keywords):
                education_lines.append(line.strip())

        return ' | '.join(education_lines[:3])  # Limit to 3 most relevant lines

    def analyze_cv(self, file_path: str) -> CVCandidate:
        """Analyze a CV file and return structured data"""
        start_time = time.time()

        # Extract text
        text, confidence, extraction_method = self.doc_processor.extract_text(file_path)

        if text.startswith("Error:"):
            return CVCandidate(
                name="Error",
                file_path=file_path,
                ocr_engine=extraction_method,
                processing_time=time.time() - start_time,
                confidence=0.0
            )

        # Extract structured information
        info = self.extract_candidate_info(text)

        # Create candidate object
        candidate = CVCandidate(
            name=info['name'],
            file_path=file_path,
            email=info['email'],
            phone=info['phone'],
            experience_years=info['experience_years'],
            skills=info['skills'],
            education=info['education'],
            ocr_engine=extraction_method,
            processing_time=time.time() - start_time,
            confidence=confidence
        )

        return candidate


class JobAnalyzer:
    """Job description analyzer"""

    def __init__(self):
        self.doc_processor = DocumentProcessor()
        self.skills_extractor = SmartSkillsExtractor()

    def analyze_job(self, file_path: str) -> JobDescription:
        """Analyze job description file"""
        # Extract text
        text, confidence, extraction_method = self.doc_processor.extract_text(file_path)

        if text.startswith("Error:"):
            return JobDescription(
                title="Error",
                file_path=file_path,
                description=text
            )

        # Extract information
        title = self._extract_job_title(text)
        required_skills = self.skills_extractor.extract_skills(text)
        experience_required = self._extract_required_experience(text)
        education_required = self._extract_required_education(text)

        return JobDescription(
            title=title,
            file_path=file_path,
            required_skills=required_skills,
            experience_required=experience_required,
            education_required=education_required,
            description=text[:500]  # First 500 chars as summary
        )

    def _extract_job_title(self, text: str) -> str:
        """Extract job title"""
        lines = text.split('\n')[:5]

        job_keywords = ['developer', 'engineer', 'manager', 'analyst', 'specialist', 'coordinator']

        for line in lines:
            line = line.strip()
            if any(keyword in line.lower() for keyword in job_keywords):
                return line

        # Fallback to first non-empty line
        for line in lines:
            if line.strip():
                return line.strip()

        return "Unknown Position"

    def _extract_required_experience(self, text: str) -> float:
        """Extract required experience from job description"""
        patterns = [
            r'(\d+)\s*(?:\+)?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)',
            r'minimum\s*(\d+)\s*(?:years?|yrs?)',
            r'at least\s*(\d+)\s*(?:years?|yrs?)'
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text.lower())
            if matches:
                return float(max(matches))

        return 0.0

    def _extract_required_education(self, text: str) -> str:
        """Extract required education"""
        education_patterns = [
            r'bachelor[\'s]*\s*degree',
            r'master[\'s]*\s*degree',
            r'phd',
            r'doctorate'
        ]

        text_lower = text.lower()
        found_education = []

        for pattern in education_patterns:
            if re.search(pattern, text_lower):
                found_education.append(pattern.replace(r'[\'s]*', "'s").replace(r'\s*', ' '))

        return ', '.join(found_education)


class CVMatchingEngine:
    """Advanced CV matching and scoring engine"""

    def __init__(self):
        self.cv_analyzer = CVAnalyzer()
        self.job_analyzer = JobAnalyzer()

    def calculate_match_score(self, candidate: CVCandidate, job: JobDescription) -> Dict[str, float]:
        """Calculate detailed matching scores"""
        scores = {}

        # Skills matching (40% weight)
        scores['skills'] = self._calculate_skills_score(candidate.skills, job.required_skills)

        # Experience matching (30% weight)
        scores['experience'] = self._calculate_experience_score(
            candidate.experience_years, job.experience_required
        )

        # Education matching (20% weight)
        scores['education'] = self._calculate_education_score(
            candidate.education, job.education_required
        )

        # Overall confidence (10% weight)
        scores['confidence'] = candidate.confidence * 100

        # Calculate weighted overall score
        scores['overall'] = (
                scores['skills'] * 0.4 +
                scores['experience'] * 0.3 +
                scores['education'] * 0.2 +
                scores['confidence'] * 0.1
        )

        return scores

    def _calculate_skills_score(self, candidate_skills: List[str], required_skills: List[str]) -> float:
        """Calculate skills matching score"""
        if not required_skills:
            return 100.0

        candidate_skills_lower = [skill.lower() for skill in candidate_skills]
        required_skills_lower = [skill.lower() for skill in required_skills]

        matching_skills = [
            skill for skill in required_skills_lower
            if skill in candidate_skills_lower
        ]

        score = (len(matching_skills) / len(required_skills_lower)) * 100
        return min(score, 100.0)

    def _calculate_experience_score(self, candidate_exp: float, required_exp: float) -> float:
        """Calculate experience matching score"""
        if required_exp == 0:
            return 100.0

        if candidate_exp >= required_exp:
            return 100.0
        else:
            # Partial credit for partial experience
            score = (candidate_exp / required_exp) * 100
            return max(score, 0.0)

    def _calculate_education_score(self, candidate_edu: str, required_edu: str) -> float:
        """Calculate education matching score"""
        if not required_edu:
            return 100.0

        candidate_edu_lower = candidate_edu.lower()
        required_edu_lower = required_edu.lower()

        # Simple keyword matching for education
        education_keywords = ['bachelor', 'master', 'phd', 'doctorate', 'degree']

        score = 0.0
        total_requirements = 0

        for keyword in education_keywords:
            if keyword in required_edu_lower:
                total_requirements += 1
                if keyword in candidate_edu_lower:
                    score += 1

        if total_requirements == 0:
            return 50.0  # Neutral score if no specific requirements

        return (score / total_requirements) * 100

    def rank_candidates(self, candidates: List[CVCandidate], job: JobDescription) -> List[
        Tuple[CVCandidate, Dict[str, float]]]:
        """Rank candidates against job requirements"""
        ranked_candidates = []

        for candidate in candidates:
            scores = self.calculate_match_score(candidate, job)
            ranked_candidates.append((candidate, scores))

        # Sort by overall score (descending)
        ranked_candidates.sort(key=lambda x: x[1]['overall'], reverse=True)

        return ranked_candidates


class FileMonitor(FileSystemEventHandler):
    """Monitor CV directory for new files"""

    def __init__(self, cv_matcher):
        self.cv_matcher = cv_matcher
        self.processed_files = set()
        self.processing_lock = threading.Lock()

    def on_created(self, event):
        if not event.is_directory:
            file_path = event.src_path
            if self._is_cv_file(file_path) and file_path not in self.processed_files:
                logger.info(f"New CV detected: {file_path}")
                self.processed_files.add(file_path)

                # Process in a separate thread to avoid async issues
                thread = threading.Thread(target=self._process_cv_sync, args=(file_path,))
                thread.daemon = True
                thread.start()

    def _process_cv_sync(self, file_path: str):
        """Process CV synchronously in thread"""
        with self.processing_lock:
            try:
                # Wait a bit for file to be fully written
                time.sleep(2)

                if os.path.exists(file_path):
                    logger.info(f"Processing new CV: {file_path}")
                    self.cv_matcher.process_new_cv_sync(file_path)
                else:
                    logger.warning(f"File disappeared: {file_path}")

            except Exception as e:
                logger.error(f"Error processing new CV {file_path}: {e}")

    def _is_cv_file(self, file_path: str) -> bool:
        """Check if file is a CV/resume"""
        extensions = ['.pdf', '.docx', '.txt', '.png', '.jpg', '.jpeg', '.bmp', '.tiff']
        return any(file_path.lower().endswith(ext) for ext in extensions)


class ProfessionalCVMatcher:
    """Main CV matching system"""

    def __init__(self, cv_directory: str = "sample_data/cvs", job_directory: str = "sample_data/jobs"):
        self.cv_directory = Path(cv_directory)
        self.job_directory = Path(job_directory)
        self.results_directory = Path("results")

        # Create directories
        self.cv_directory.mkdir(parents=True, exist_ok=True)
        self.job_directory.mkdir(parents=True, exist_ok=True)
        self.results_directory.mkdir(parents=True, exist_ok=True)

        self.matching_engine = CVMatchingEngine()
        self.file_monitor = None

        # Cache for processed files
        self.cache_file = Path("processed_cache.pkl")
        self.processed_cache = self._load_cache()

        logger.info(f"CV Matcher initialized - CV dir: {cv_directory}, Job dir: {job_directory}")

    def _load_cache(self) -> Dict[str, Any]:
        """Load processing cache"""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logger.error(f"Cache loading failed: {e}")
        return {}

    def _save_cache(self):
        """Save processing cache"""
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.processed_cache, f)
        except Exception as e:
            logger.error(f"Cache saving failed: {e}")

    def _get_file_hash(self, file_path: str) -> str:
        """Get file hash for caching"""
        try:
            with open(file_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except:
            return ""

    def process_cv_files(self) -> List[CVCandidate]:
        """Process all CV files in directory"""
        candidates = []
        cv_files = list(self.cv_directory.glob("**/*"))
        cv_files = [f for f in cv_files if f.is_file() and self._is_valid_file(f)]

        logger.info(f"Processing {len(cv_files)} CV files...")

        for cv_file in cv_files:
            try:
                file_hash = self._get_file_hash(str(cv_file))

                # Check cache
                if str(cv_file) in self.processed_cache and self.processed_cache[str(cv_file)].get('hash') == file_hash:
                    candidate_data = self.processed_cache[str(cv_file)]['candidate']
                    candidate = CVCandidate(**candidate_data)
                    logger.info(f"Loaded from cache: {candidate.name}")
                else:
                    # Process new file
                    candidate = self.matching_engine.cv_analyzer.analyze_cv(str(cv_file))

                    # Cache result
                    self.processed_cache[str(cv_file)] = {
                        'hash': file_hash,
                        'candidate': asdict(candidate)
                    }

                    logger.info(f"Processed CV: {candidate.name} ({candidate.processing_time:.2f}s)")

                candidates.append(candidate)

            except Exception as e:
                logger.error(f"Error processing {cv_file}: {e}")

        self._save_cache()
        return candidates

    def process_job_files(self) -> List[JobDescription]:
        """Process all job description files"""
        jobs = []
        job_files = list(self.job_directory.glob("**/*"))
        job_files = [f for f in job_files if f.is_file() and self._is_valid_file(f)]

        logger.info(f"Processing {len(job_files)} job description files...")

        for job_file in job_files:
            try:
                job = self.matching_engine.job_analyzer.analyze_job(str(job_file))
                jobs.append(job)
                logger.info(f"Processed job: {job.title}")
            except Exception as e:
                logger.error(f"Error processing {job_file}: {e}")

        return jobs

    def _is_valid_file(self, file_path: Path) -> bool:
        """Check if file is valid for processing"""
        valid_extensions = ['.pdf', '.docx', '.txt', '.png', '.jpg', '.jpeg', '.bmp', '.tiff']
        return file_path.suffix.lower() in valid_extensions

    def run_matching_analysis(self):
        """Run complete matching analysis"""
        logger.info("Starting comprehensive CV matching analysis...")

        # Process all files
        candidates = self.process_cv_files()
        jobs = self.process_job_files()

        if not candidates:
            logger.warning("No candidates found!")
            return

        if not jobs:
            logger.warning("No job descriptions found!")
            return

        # Generate results for each job
        all_results = {}

        for job in jobs:
            logger.info(f"Matching candidates for: {job.title}")

            # Rank candidates for this job
            ranked_candidates = self.matching_engine.rank_candidates(candidates, job)

            # Store results
            all_results[job.title] = {
                'job': asdict(job),
                'candidates': [
                    {
                        'candidate': asdict(candidate),
                        'scores': scores
                    }
                    for candidate, scores in ranked_candidates
                ]
            }

            # Print top 5 candidates
            print(f"\n{'=' * 80}")
            print(f"TOP CANDIDATES FOR: {job.title}")
            print(f"{'=' * 80}")

            for i, (candidate, scores) in enumerate(ranked_candidates[:5], 1):
                print(f"\n{i}. {candidate.name}")
                print(f"   Overall Score: {scores['overall']:.1f}%")
                print(
                    f"   Skills: {scores['skills']:.1f}% | Experience: {scores['experience']:.1f}% | Education: {scores['education']:.1f}%")
                print(f"   File: {Path(candidate.file_path).name}")
                print(f"   Email: {candidate.email}")
                print(f"   Experience: {candidate.experience_years} years")
                print(f"   Key Skills: {', '.join(candidate.skills[:5])}")

        # Save detailed results
        self._save_results(all_results)

        # Generate summary report
        self._generate_summary_report(all_results)

    def _save_results(self, results: Dict[str, Any]):
        """Save detailed results to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = self.results_directory / f"cv_matching_results_{timestamp}.json"

        try:
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)

            logger.info(f"Detailed results saved to: {results_file}")
        except Exception as e:
            logger.error(f"Error saving results: {e}")

    def _generate_summary_report(self, results: Dict[str, Any]):
        """Generate summary report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = self.results_directory / f"cv_matching_summary_{timestamp}.txt"

        try:
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write("CV MATCHING ANALYSIS SUMMARY\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Total Jobs Analyzed: {len(results)}\n\n")

                for job_title, job_data in results.items():
                    f.write(f"\nJOB: {job_title}\n")
                    f.write("-" * 40 + "\n")

                    candidates = job_data['candidates']
                    f.write(f"Total Candidates: {len(candidates)}\n")

                    if candidates:
                        top_candidate = candidates[0]
                        f.write(f"Top Candidate: {top_candidate['candidate']['name']}\n")
                        f.write(f"Top Score: {top_candidate['scores']['overall']:.1f}%\n")

                        # Score distribution
                        scores = [c['scores']['overall'] for c in candidates]
                        f.write(f"Score Range: {min(scores):.1f}% - {max(scores):.1f}%\n")
                        f.write(f"Average Score: {np.mean(scores):.1f}%\n")

                    f.write("\n")

            logger.info(f"Summary report saved to: {report_file}")
        except Exception as e:
            logger.error(f"Error generating summary: {e}")

    def process_new_cv_sync(self, file_path: str):
        """Process a newly added CV file synchronously"""
        try:
            candidate = self.matching_engine.cv_analyzer.analyze_cv(file_path)
            logger.info(f"Processed new CV: {candidate.name}")

            # Update cache
            file_hash = self._get_file_hash(file_path)
            self.processed_cache[file_path] = {
                'hash': file_hash,
                'candidate': asdict(candidate)
            }
            self._save_cache()

            # Re-run analysis with new candidate
            print(f"\n📄 NEW CV PROCESSED: {candidate.name}")
            print(f"   File: {Path(file_path).name}")
            print(f"   Skills: {', '.join(candidate.skills[:3])}")
            print(f"   Experience: {candidate.experience_years} years")
            print("   Running full analysis...")

            self.run_matching_analysis()

        except Exception as e:
            logger.error(f"Error processing new CV {file_path}: {e}")

    def start_monitoring(self):
        """Start monitoring CV directory for new files"""
        if not MONITORING_AVAILABLE:
            logger.warning("File monitoring not available - install watchdog")
            return

        self.file_monitor = FileMonitor(self)
        observer = Observer()
        observer.schedule(self.file_monitor, str(self.cv_directory), recursive=True)
        observer.start()

        logger.info(f"Started monitoring {self.cv_directory} for new CV files")

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\nStopping CV monitoring...")
            observer.stop()
        observer.join()


def check_and_install_dependencies():
    """Check dependencies and provide installation guidance"""
    print("\n" + "=" * 60)
    print("DEPENDENCY CHECK")
    print("=" * 60)

    missing_packages = []

    # Check core packages
    packages_to_check = {
        'paddleocr': 'PaddleOCR (OCR engine)',
        'easyocr': 'EasyOCR (OCR engine)',
        'transformers': 'Transformers (for TrOCR)',
        'torch': 'PyTorch (for TrOCR)',
        'pytesseract': 'Tesseract (OCR fallback)',
        'PyPDF2': 'PDF processing',
        'fitz': 'PyMuPDF (better PDF processing)',
        'docx': 'Word document processing',
        'PIL': 'Pillow (image processing)',
        'cv2': 'OpenCV (image preprocessing)',
        'numpy': 'NumPy (numerical computing)',
        'watchdog': 'File monitoring',
        'sentence_transformers': 'Semantic matching (optional)'
    }

    available_packages = []

    for package, description in packages_to_check.items():
        try:
            __import__(package)
            print(f"✓ {description}")
            available_packages.append(package)
        except ImportError:
            print(f"✗ {description}")
            missing_packages.append((package, description))

    # Check if we have at least one OCR engine
    ocr_engines = ['paddleocr', 'easyocr', 'pytesseract']
    available_ocr = [pkg for pkg in ocr_engines if pkg in available_packages]

    print(f"\n📊 Status:")
    print(f"   Available OCR engines: {len(available_ocr)}/3")
    print(f"   Total packages available: {len(available_packages)}/{len(packages_to_check)}")

    if not available_ocr:
        print("\n❌ CRITICAL: No OCR engines available!")
        print("   Install at least one: pip install easyocr paddleocr pytesseract")
        return False

    if missing_packages:
        print(f"\n📋 Missing packages ({len(missing_packages)}):")

        # Group by installation priority
        critical = []
        optional = []

        for package, desc in missing_packages:
            if package in ['easyocr', 'paddleocr', 'PyPDF2', 'PIL', 'numpy']:
                critical.append(package)
            else:
                optional.append(package)

        if critical:
            print(f"\n   🔴 Critical (install these first):")
            print(f"      pip install {' '.join(critical)}")

        if optional:
            print(f"\n   🟡 Optional (for enhanced features):")
            print(f"      pip install {' '.join(optional)}")

        print(f"\n   💡 Or install everything:")
        print(f"      pip install {' '.join([p for p, _ in missing_packages])}")

    print(f"\n✅ System ready with {len(available_ocr)} OCR engine(s)!")
    return True


def main():
    """Main function with CLI interface"""
    parser = argparse.ArgumentParser(description="Professional CV Matcher with OCR")
    parser.add_argument('--cv-dir', default='sample_data/cvs', help='CV files directory')
    parser.add_argument('--job-dir', default='sample_data/jobs', help='Job description files directory')
    parser.add_argument('--mode', choices=['analyze', 'monitor', 'test', 'check'], default='analyze',
                        help='Operation mode')
    parser.add_argument('--ocr-engine', choices=['auto', 'paddleocr', 'easyocr', 'trocr', 'tesseract'],
                        default='auto', help='OCR engine to use')
    parser.add_argument('--skip-check', action='store_true', help='Skip dependency check')

    args = parser.parse_args()

    print("Professional CV Matcher with Advanced OCR")
    print("=" * 50)

    # Check dependencies unless skipped
    if not args.skip_check and args.mode != 'check':
        if not check_and_install_dependencies():
            print("\nPlease install missing dependencies and try again.")
            return

    if args.mode == 'check':
        check_and_install_dependencies()
        return

    # Show available engines
    print("\nAvailable OCR Engines:")
    working_engines = 0
    for engine, available in OCR_ENGINES.items():
        status = "✓" if available else "✗"
        print(f"  {status} {engine}")
        if available:
            working_engines += 1

    if working_engines == 0:
        print("\n❌ No OCR engines available!")
        print("Install at least one: pip install easyocr paddleocr")
        print("Run 'python cv_matcher_fixed.py --mode check' for detailed guidance")
        return

    print(f"\n✅ Ready with {working_engines} OCR engine(s)")

    # Initialize matcher
    try:
        matcher = ProfessionalCVMatcher(args.cv_dir, args.job_dir)
    except Exception as e:
        print(f"\n❌ Initialization failed: {e}")
        print("This might be due to missing dependencies or permission issues.")
        return

    try:
        if args.mode == 'analyze':
            print(f"\n🔍 Analyzing CVs in '{args.cv_dir}' against jobs in '{args.job_dir}'...")
            matcher.run_matching_analysis()

        elif args.mode == 'monitor':
            print(f"\n👁️ Monitoring '{args.cv_dir}' for new CV files...")
            print("Drop any CV file (PDF, image, Word doc) into the folder for instant analysis!")
            print("Press Ctrl+C to stop")
            matcher.start_monitoring()

        elif args.mode == 'test':
            test_ocr_engines()

    except KeyboardInterrupt:
        print("\n\n👋 Goodbye! Analysis results are saved in the 'results' folder.")
    except Exception as e:
        logger.error(f"Runtime error: {e}")
        print(f"\n❌ Error: {e}")
        print("Check the logs in 'cv_matcher.log' for details.")


def test_ocr_engines():
    """Test available OCR engines"""
    print("\nTesting OCR Engines...")
    print("-" * 30)

    # Create a simple test
    print("Testing OCR engine initialization...")

    ocr_engine = AdvancedOCREngine()

    print(f"\nInitialized engines: {list(ocr_engine.engines.keys())}")

    if os.path.exists('test_image.png'):
        print("\nTesting with test_image.png...")
        for engine_name in ['easyocr', 'paddleocr', 'trocr', 'tesseract']:
            if engine_name in ocr_engine.engines:
                try:
                    start_time = time.time()
                    text, confidence, used_engine = ocr_engine.extract_text('test_image.png', engine_name)
                    processing_time = time.time() - start_time

                    print(f"\n{engine_name.upper()}:")
                    print(f"  Processing time: {processing_time:.2f}s")
                    print(f"  Confidence: {confidence:.2f}")
                    print(f"  Text preview: {text[:100]}...")
                except Exception as e:
                    print(f"\n{engine_name.upper()}: Error - {e}")
    else:
        print("\nCreate 'test_image.png' with some text to test OCR engines.")

    print("\nEngine test complete!")


if __name__ == "__main__":
    main()