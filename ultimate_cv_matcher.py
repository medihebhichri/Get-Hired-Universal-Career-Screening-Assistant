#!/usr/bin/env python3
"""
Fixed Ultimate CV Matcher - Windows Compatible with Working LLM
Path: ultimate_cv_matcher.py
"""

import os
import sys
import json
import asyncio
import logging
import time
import re
import hashlib
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor
import warnings

# Fix Windows encoding issues
if sys.platform == "win32":
    import locale

    locale.setlocale(locale.LC_ALL, '')

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Enhanced imports with fallbacks
DEPENDENCIES = {
    'cv2': False, 'PIL': False, 'numpy': False,
    'paddleocr': False, 'easyocr': False, 'tesseract': False,
    'requests': False, 'beautifulsoup4': False,
    'pandas': False, 'aiohttp': False
}

# Core image processing
try:
    import cv2
    import numpy as np
    from PIL import Image, ImageEnhance

    DEPENDENCIES.update({'cv2': True, 'PIL': True, 'numpy': True})
    print("✓ Image processing available")
except ImportError as e:
    print(f"✗ Missing image processing: {e}")

# OCR engines
try:
    from paddleocr import PaddleOCR

    DEPENDENCIES['paddleocr'] = True
    print("✓ PaddleOCR available")
except ImportError:
    print("✗ PaddleOCR not available")

try:
    import easyocr

    DEPENDENCIES['easyocr'] = True
    print("✓ EasyOCR available")
except ImportError:
    print("✗ EasyOCR not available")

try:
    import pytesseract

    DEPENDENCIES['tesseract'] = True
    print("✓ Tesseract available")
except ImportError:
    print("✗ Tesseract not available")

# Web scraping
try:
    import requests
    from bs4 import BeautifulSoup

    DEPENDENCIES.update({'requests': True, 'beautifulsoup4': True})
    print("✓ Web scraping available")
except ImportError:
    print("✗ Web scraping not available")

try:
    import aiohttp

    DEPENDENCIES['aiohttp'] = True
    print("✓ Async HTTP available")
except ImportError:
    print("✗ Async HTTP not available")

# Document processing
try:
    import PyPDF2
    import fitz  # PyMuPDF

    PDF_AVAILABLE = True
    print("✓ PDF processing available")
except ImportError:
    PDF_AVAILABLE = False
    print("✗ PDF processing not available")

try:
    import docx

    DOCX_AVAILABLE = True
    print("✓ DOCX processing available")
except ImportError:
    DOCX_AVAILABLE = False
    print("✗ DOCX processing not available")

try:
    import pandas as pd

    DEPENDENCIES['pandas'] = True
    print("✓ Pandas available")
except ImportError:
    print("✗ Pandas not available")

# Configure logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ultimate_cv_matcher.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class URLInfo:
    """Information about extracted URLs"""
    url: str
    type: str  # linkedin, github, portfolio, other
    platform: str
    is_valid: bool = True
    extracted_data: Dict[str, Any] = None

    def __post_init__(self):
        if self.extracted_data is None:
            self.extracted_data = {}


@dataclass
class CandidateProfile:
    """Enhanced candidate profile with URL data"""
    name: str
    email: str
    phone: str
    experience_years: float
    skills: List[str]
    education: str
    urls: List[URLInfo]

    # Analysis scores
    final_score: float = 0.0
    skills_score: float = 0.0
    experience_score: float = 0.0
    url_bonus: float = 0.0

    # Metadata
    file_path: str = ""
    processing_time: float = 0.0
    extraction_method: str = ""
    llm_analysis: str = ""

    def __post_init__(self):
        if not self.skills:
            self.skills = []
        if not self.urls:
            self.urls = []


class LLMClient:
    """Fixed LLM client with proper error handling"""

    def __init__(self):
        self.available_providers = []
        self.current_provider = None
        self._check_providers()

    def _check_providers(self):
        """Check available LLM providers"""
        providers = [
            ("localhost:1234", "LM Studio"),
            ("localhost:11434", "Ollama"),
            ("localhost:8080", "Text Generation WebUI")
        ]

        for endpoint, name in providers:
            if self._test_endpoint(endpoint):
                self.available_providers.append((endpoint, name))
                if not self.current_provider:
                    self.current_provider = endpoint
                logger.info(f"✓ {name} available at {endpoint}")
            else:
                logger.info(f"✗ {name} not available at {endpoint}")

    def _test_endpoint(self, endpoint: str) -> bool:
        """Test if LLM endpoint is available"""
        if not DEPENDENCIES['requests']:
            return False

        try:
            url = f"http://{endpoint}/v1/models"
            response = requests.get(url, timeout=5)
            return response.status_code == 200
        except:
            return False

    async def analyze_candidate(self, candidate_data: Dict[str, Any], job_description: str) -> str:
        """Analyze candidate using LLM with proper error handling"""
        if not self.current_provider:
            return self._fallback_analysis(candidate_data, job_description)

        try:
            # Create analysis prompt
            prompt = self._create_analysis_prompt(candidate_data, job_description)

            # Use sync request for better reliability
            result = self._sync_llm_request(prompt)

            return result if result else self._fallback_analysis(candidate_data, job_description)

        except Exception as e:
            logger.error(f"LLM analysis failed: {e}")
            return self._fallback_analysis(candidate_data, job_description)

    def _create_analysis_prompt(self, candidate_data: Dict[str, Any], job_description: str) -> str:
        """Create analysis prompt for LLM"""
        urls_info = ""
        if candidate_data.get('urls'):
            urls_info = "\nOnline Presence:\n"
            for url_info in candidate_data['urls']:
                platform = url_info.get('platform', 'Website')
                url = url_info.get('url', '')
                extracted_data = url_info.get('extracted_data', {})

                urls_info += f"- {platform}: {url}\n"

                if extracted_data:
                    if 'repositories' in extracted_data:
                        repos = extracted_data['repositories'][:3]
                        urls_info += f"  Repositories: {', '.join(repos)}\n"
                    if 'technologies' in extracted_data:
                        techs = extracted_data['technologies'][:5]
                        urls_info += f"  Technologies: {', '.join(techs)}\n"

        prompt = f"""Analyze this candidate for the job position.

Job Requirements:
{job_description[:800]}

Candidate Profile:
Name: {candidate_data.get('name', 'Unknown')}
Experience: {candidate_data.get('experience_years', 0)} years
Skills: {', '.join(candidate_data.get('skills', [])[:10])}
Education: {candidate_data.get('education', 'Not specified')}
{urls_info}

Provide a brief analysis focusing on:
1. Skills match with job requirements
2. Experience level appropriateness  
3. Online presence and portfolio quality (if available)
4. Overall recommendation

Keep the analysis concise (max 200 words)."""

        return prompt

    def _sync_llm_request(self, prompt: str) -> Optional[str]:
        """Make sync LLM request"""
        try:
            url = f"http://{self.current_provider}/v1/chat/completions"

            payload = {
                "model": "local-model",
                "messages": [
                    {"role": "system", "content": "You are an expert HR analyst."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 300,
                "temperature": 0.3
            }

            response = requests.post(url, json=payload, timeout=30)

            if response.status_code == 200:
                data = response.json()
                return data['choices'][0]['message']['content']

        except Exception as e:
            logger.error(f"Sync LLM request failed: {e}")

        return None

    def _fallback_analysis(self, candidate_data: Dict[str, Any], job_description: str) -> str:
        """Fallback analysis when LLM is unavailable"""
        name = candidate_data.get('name', 'Candidate')
        experience = candidate_data.get('experience_years', 0)
        skills = candidate_data.get('skills', [])
        urls = candidate_data.get('urls', [])

        analysis = f"Analysis for {name}:\n\n"

        # Experience assessment
        if experience >= 5:
            analysis += "✓ Senior level experience\n"
        elif experience >= 2:
            analysis += "○ Mid-level experience\n"
        else:
            analysis += "△ Junior level experience\n"

        # Skills assessment
        if len(skills) >= 5:
            analysis += "✓ Strong technical skill set\n"
        elif len(skills) >= 3:
            analysis += "○ Adequate technical skills\n"
        else:
            analysis += "△ Limited technical skills shown\n"

        # Online presence
        if urls:
            platforms = []
            for url in urls:
                platform = url.get('platform', 'Website')
                platforms.append(platform)
            analysis += f"✓ Online presence: {', '.join(set(platforms))}\n"
        else:
            analysis += "△ No online presence detected\n"

        analysis += "\nRecommendation: Review based on role requirements."

        return analysis


class EnhancedOCRProcessor:
    """Fixed OCR with better error handling"""

    def __init__(self):
        self.engines = {}
        self._initialize_engines()

    def _initialize_engines(self):
        """Initialize available OCR engines"""
        # EasyOCR - Most reliable
        if DEPENDENCIES['easyocr']:
            try:
                self.engines['easyocr'] = easyocr.Reader(['en'], gpu=False)
                logger.info("✓ EasyOCR initialized")
            except Exception as e:
                logger.warning(f"EasyOCR init failed: {e}")

        # PaddleOCR - Fixed deprecated parameters
        if DEPENDENCIES['paddleocr']:
            try:
                # Try different initialization approaches
                try:
                    self.engines['paddleocr'] = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
                    logger.info("✓ PaddleOCR initialized")
                except Exception as e1:
                    try:
                        self.engines['paddleocr'] = PaddleOCR(use_angle_cls=True, lang='en')
                        logger.info("✓ PaddleOCR initialized (fallback)")
                    except Exception as e2:
                        logger.warning(f"PaddleOCR init failed: {e2}")
            except Exception as e:
                logger.warning(f"PaddleOCR init failed: {e}")

        # Tesseract
        if DEPENDENCIES['tesseract']:
            try:
                pytesseract.get_tesseract_version()
                self.engines['tesseract'] = pytesseract
                logger.info("✓ Tesseract initialized")
            except Exception as e:
                logger.warning(f"Tesseract init failed: {e}")

    def extract_text(self, image_path: str) -> Tuple[str, float, str]:
        """Extract text using best available engine"""
        if 'easyocr' in self.engines:
            return self._extract_easyocr(image_path)
        elif 'paddleocr' in self.engines:
            return self._extract_paddleocr(image_path)
        elif 'tesseract' in self.engines:
            return self._extract_tesseract(image_path)
        else:
            return "Error: No OCR engines available", 0.0, "none"

    def _extract_easyocr(self, image_path: str) -> Tuple[str, float, str]:
        """Extract text using EasyOCR"""
        try:
            results = self.engines['easyocr'].readtext(image_path)

            texts = []
            confidences = []

            for (bbox, text, confidence) in results:
                if confidence > 0.5:  # Filter low confidence
                    texts.append(text)
                    confidences.append(confidence)

            full_text = '\n'.join(texts)
            avg_confidence = np.mean(confidences) if confidences else 0.0

            return full_text, avg_confidence, "easyocr"

        except Exception as e:
            logger.error(f"EasyOCR extraction failed: {e}")
            return "", 0.0, "easyocr_failed"

    def _extract_paddleocr(self, image_path: str) -> Tuple[str, float, str]:
        """Extract text using PaddleOCR"""
        try:
            result = self.engines['paddleocr'].ocr(image_path, cls=True)

            texts = []
            confidences = []

            if result and result[0]:
                for line in result[0]:
                    if line and len(line) >= 2:
                        text, confidence = line[1]
                        if confidence > 0.5:
                            texts.append(text)
                            confidences.append(confidence)

            full_text = '\n'.join(texts)
            avg_confidence = np.mean(confidences) if confidences else 0.0

            return full_text, avg_confidence, "paddleocr"

        except Exception as e:
            logger.error(f"PaddleOCR extraction failed: {e}")
            return "", 0.0, "paddleocr_failed"

    def _extract_tesseract(self, image_path: str) -> Tuple[str, float, str]:
        """Extract text using Tesseract"""
        try:
            text = pytesseract.image_to_string(Image.open(image_path))
            return text, 0.75, "tesseract"  # Assume decent confidence

        except Exception as e:
            logger.error(f"Tesseract extraction failed: {e}")
            return "", 0.0, "tesseract_failed"


class EnhancedDocumentProcessor:
    """Enhanced document processor with URL extraction"""

    def __init__(self):
        self.ocr_processor = EnhancedOCRProcessor()

    def extract_text(self, file_path: str) -> Tuple[str, float, str]:
        """Extract text from document"""
        if not os.path.exists(file_path):
            return f"Error: File not found - {file_path}", 0.0, "error"

        extension = Path(file_path).suffix.lower()

        try:
            if extension == '.txt':
                text, confidence, method = self._extract_txt(file_path)
            elif extension == '.pdf':
                text, confidence, method = self._extract_pdf(file_path)
            elif extension == '.docx' and DOCX_AVAILABLE:
                text, confidence, method = self._extract_docx(file_path)
            elif extension in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']:
                text, confidence, method = self.ocr_processor.extract_text(file_path)
            else:
                return f"Error: Unsupported format {extension}", 0.0, "error"

            return text, confidence, method

        except Exception as e:
            return f"Error extracting text: {e}", 0.0, "error"

    def _extract_txt(self, file_path: str) -> Tuple[str, float, str]:
        """Extract text from TXT file"""
        encodings = ['utf-8', 'latin-1', 'cp1252']

        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read(), 1.0, "direct_text"
            except UnicodeDecodeError:
                continue

        return "Error: Could not decode text file", 0.0, "error"

    def _extract_pdf(self, file_path: str) -> Tuple[str, float, str]:
        """Extract text from PDF"""
        if not PDF_AVAILABLE:
            return "Error: PDF processing not available", 0.0, "error"

        try:
            # Try PyMuPDF first
            doc = fitz.open(file_path)
            text = ""
            for page in doc:
                text += page.get_text() + "\n"
            doc.close()

            if text.strip() and len(text.strip()) > 50:
                return text, 1.0, "direct_pdf"

            # Fallback to PyPDF2
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"

                if text.strip() and len(text.strip()) > 50:
                    return text, 1.0, "pypdf2"

            return "Error: Could not extract text from PDF", 0.0, "pdf_failed"

        except Exception as e:
            return f"Error reading PDF: {e}", 0.0, "error"

    def _extract_docx(self, file_path: str) -> Tuple[str, float, str]:
        """Extract text from DOCX"""
        try:
            doc = docx.Document(file_path)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return text, 1.0, "direct_docx"
        except Exception as e:
            return f"Error reading DOCX: {e}", 0.0, "error"


class EnhancedUltimateCVMatcher:
    """Enhanced CV matcher with fixed LLM integration"""

    def __init__(self, cvs_directory: str = "sample_data/cvs",
                 jobs_directory: str = "sample_data/jobs",
                 output_directory: str = "batch_results"):
        self.cvs_dir = Path(cvs_directory)
        self.jobs_dir = Path(jobs_directory)
        self.output_dir = Path(output_directory)

        # Create directories
        self.cvs_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)

        # Initialize components
        self.doc_processor = EnhancedDocumentProcessor()
        self.llm_client = LLMClient()

        logger.info("Enhanced CV Matcher initialized")
        logger.info(f"CVs: {cvs_directory}, Jobs: {jobs_directory}, Output: {output_directory}")

    def process_cv(self, cv_file: Path) -> Optional[Dict[str, Any]]:
        """Process a single CV file"""
        start_time = time.time()

        try:
            logger.info(f"Processing CV: {cv_file.name}")

            # Extract text
            text, confidence, method = self.doc_processor.extract_text(str(cv_file))

            if text.startswith("Error:"):
                logger.error(f"Failed to process {cv_file.name}: {text}")
                return None

            # Extract candidate information
            candidate_data = self._extract_candidate_info(text)
            candidate_data['file_path'] = str(cv_file)
            candidate_data['processing_time'] = time.time() - start_time
            candidate_data['extraction_method'] = method

            logger.info(
                f"Processed {candidate_data['candidate_name']}: {len(candidate_data['cv_skills'])} skills, {len(candidate_data['urls'])} URLs")
            return candidate_data

        except Exception as e:
            logger.error(f"Error processing {cv_file.name}: {e}")
            return None

    def _extract_candidate_info(self, text: str) -> Dict[str, Any]:
        """Extract candidate information from text"""
        # Extract basic info
        name = self._extract_name(text)
        email = self._extract_email(text)
        phone = self._extract_phone(text)
        experience_years = self._extract_experience(text)
        skills = self._extract_skills(text)
        education = self._extract_education(text)
        urls = self._extract_urls(text)

        return {
            'candidate_name': name,
            'email': email,
            'phone': phone,
            'experience_years': experience_years,
            'cv_skills': skills,
            'education': education,
            'urls': urls
        }

    def _extract_name(self, text: str) -> str:
        """Extract candidate name"""
        lines = text.split('\n')[:5]

        for line in lines:
            line = line.strip()
            if 2 <= len(line.split()) <= 4 and len(line) < 50:
                alpha_ratio = sum(c.isalpha() or c.isspace() for c in line) / len(line)
                if alpha_ratio > 0.8 and not any(char in line for char in '@.()[]{}0-9'):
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
            r'\d{3}-\d{3}-\d{4}',
            r'\+\d{1,3}\s*\d{1,4}\s*\d{1,4}\s*\d{1,4}'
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

    def _extract_skills(self, text: str) -> List[str]:
        """Extract skills from text"""
        skills_database = [
            "python", "java", "javascript", "typescript", "react", "angular", "vue",
            "node.js", "express", "django", "flask", "fastapi", "spring",
            "docker", "kubernetes", "aws", "azure", "gcp", "terraform",
            "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
            "machine learning", "data science", "tensorflow", "pytorch", "pandas",
            "git", "ci/cd", "jenkins", "gitlab", "github actions",
            "html", "css", "bootstrap", "tailwind", "sass", "less",
            "api", "rest", "graphql", "microservices", "websockets"
        ]

        text_lower = text.lower()
        found_skills = []

        for skill in skills_database:
            if skill in text_lower:
                found_skills.append(skill)

        return found_skills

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

        return ' | '.join(education_lines[:3])

    def _extract_urls(self, text: str) -> List[str]:
        """Extract URLs from text"""
        url_patterns = [
            r'(?:https?://)?(?:www\.)?linkedin\.com/in/[\w\-\.]+/?',
            r'(?:https?://)?(?:www\.)?github\.com/[\w\-\.]+/?',
            r'(?:https?://)?[\w\-\.]+\.github\.io/?',
            r'(?:https?://)?(?:www\.)?[\w\-\.]+\.(?:com|org|net|io|dev|me|co)/?[\w\-\.]*',
            r'https?://[^\s<>"\']+',
        ]

        urls = []
        found_urls = set()

        for pattern in url_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                url = match.strip().rstrip('.,;:!?')
                if not url.startswith('http'):
                    url = 'https://' + url

                if url not in found_urls and len(url) > 10:
                    found_urls.add(url)
                    urls.append(url)

        return urls[:5]  # Limit to 5 URLs

    async def run_analysis(self):
        """Run complete enhanced analysis"""
        logger.info("Starting Enhanced Ultimate CV Matcher Analysis")

        # Discover files
        cv_files, job_files = self._discover_files()

        if not cv_files:
            logger.error("No CV files found!")
            return

        if not job_files:
            logger.error("No job files found!")
            return

        # Process CVs
        logger.info("Processing CV files...")
        cv_data = {}

        for cv_file in cv_files:
            candidate_data = self.process_cv(cv_file)
            if candidate_data:
                cv_data[str(cv_file)] = candidate_data

        # Process jobs
        logger.info("Processing job files...")
        job_data = {}

        for job_file in job_files:
            job_info = self._process_job(job_file)
            if job_info:
                job_data[str(job_file)] = job_info

        if not cv_data or not job_data:
            logger.error("No valid data to analyze!")
            return

        # Analyze matches
        logger.info("Analyzing CV-job matches with LLM integration...")
        results = await self._analyze_matches(cv_data, job_data)

        # Generate reports
        logger.info("Generating comprehensive reports...")
        self._generate_reports(results)

        # Display summary
        self._display_console_summary(results)

        logger.info("Enhanced analysis complete!")
        return results

    def _discover_files(self) -> Tuple[List[Path], List[Path]]:
        """Discover CV and job files"""
        cv_extensions = ['.pdf', '.docx', '.txt', '.png', '.jpg', '.jpeg', '.bmp', '.tiff']
        job_extensions = ['.pdf', '.docx', '.txt']

        cv_files = []
        for ext in cv_extensions:
            cv_files.extend(list(self.cvs_dir.glob(f"*{ext}")))

        job_files = []
        for ext in job_extensions:
            job_files.extend(list(self.jobs_dir.glob(f"*{ext}")))

        logger.info(f"Found {len(cv_files)} CV files and {len(job_files)} job files")
        return cv_files, job_files

    def _process_job(self, job_file: Path) -> Optional[Dict[str, Any]]:
        """Process a job description file"""
        try:
            logger.info(f"Processing job: {job_file.name}")

            text, confidence, method = self.doc_processor.extract_text(str(job_file))

            if text.startswith("Error:"):
                logger.error(f"Failed to process {job_file.name}: {text}")
                return None

            job_data = {
                'file_name': job_file.name,
                'file_path': str(job_file),
                'text': text,
                'job_title': self._extract_job_title(text),
                'required_skills': self._extract_job_skills(text),
                'experience_required': self._extract_required_experience(text),
                'description_preview': text[:300] + "..." if len(text) > 300 else text
            }

            logger.info(f"Processed job: {job_data['job_title']}")
            return job_data

        except Exception as e:
            logger.error(f"Error processing {job_file.name}: {e}")
            return None

    def _extract_job_title(self, text: str) -> str:
        """Extract job title"""
        lines = text.split('\n')[:10]
        job_keywords = ['developer', 'engineer', 'manager', 'analyst', 'scientist', 'specialist']

        for line in lines:
            line = line.strip()
            if any(keyword in line.lower() for keyword in job_keywords):
                return line

        return lines[0].strip() if lines and lines[0].strip() else "Unknown Position"

    def _extract_job_skills(self, text: str) -> List[str]:
        """Extract required skills from job description"""
        skills_db = [
            "python", "java", "javascript", "typescript", "react", "angular", "vue",
            "node.js", "express", "django", "flask", "fastapi", "spring",
            "docker", "kubernetes", "aws", "azure", "gcp", "terraform",
            "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
            "machine learning", "data science", "tensorflow", "pytorch", "pandas",
            "git", "ci/cd", "jenkins", "gitlab", "github actions",
            "html", "css", "bootstrap", "tailwind", "sass", "less",
            "api", "rest", "graphql", "microservices", "websockets"
        ]

        text_lower = text.lower()
        found_skills = [skill for skill in skills_db if skill in text_lower]
        return found_skills

    def _extract_required_experience(self, text: str) -> float:
        """Extract required experience"""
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

    async def _analyze_matches(self, cv_data: Dict[str, Any], job_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze CV-job matches with LLM integration"""
        results = {}

        for job_path, job_info in job_data.items():
            job_title = job_info['job_title']
            logger.info(f"Analyzing matches for: {job_title}")

            matches = []

            for cv_path, candidate_data in cv_data.items():
                try:
                    # Calculate basic scores
                    scores = self._calculate_scores(candidate_data, job_info)

                    # Get LLM analysis
                    llm_analysis = await self.llm_client.analyze_candidate(
                        candidate_data, job_info['text']
                    )

                    # Create match data
                    match_data = {
                        "candidate_name": candidate_data['candidate_name'],
                        "email": candidate_data['email'],
                        "phone": candidate_data['phone'],
                        "experience_years": candidate_data['experience_years'],
                        "file_name": Path(candidate_data['file_path']).name,
                        "final_score": scores['final_score'],
                        "skills_score": scores['skills_score'],
                        "experience_score": scores['experience_score'],
                        "url_bonus": scores.get('url_bonus', 0.0),
                        "matching_skills": scores['matching_skills'],
                        "missing_skills": scores['missing_skills'],
                        "urls": candidate_data.get('urls', []),
                        "llm_analysis": llm_analysis,
                        "recommendations": self._generate_recommendations(scores['final_score']),
                        "processing_time": candidate_data.get('processing_time', 0.0),
                        "analysis_type": "enhanced_ultimate"
                    }

                    matches.append(match_data)

                except Exception as e:
                    logger.error(f"Error analyzing {candidate_data.get('candidate_name', 'Unknown')}: {e}")
                    continue

            # Sort by final score
            matches.sort(key=lambda x: x['final_score'], reverse=True)

            results[job_path] = {
                "job_info": job_info,
                "matches": matches,
                "total_candidates": len(matches),
                "analysis_timestamp": datetime.now().isoformat()
            }

            # Log top matches
            logger.info(f"Top 3 matches for {job_title}:")
            for i, match in enumerate(matches[:3], 1):
                logger.info(f"  {i}. {match['candidate_name']} - {match['final_score']:.1f}%")

        return results

    def _calculate_scores(self, candidate_data: Dict[str, Any], job_info: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate matching scores"""
        candidate_skills = set(s.lower() for s in candidate_data.get('cv_skills', []))
        required_skills = set(s.lower() for s in job_info.get('required_skills', []))

        # Skills score
        matching_skills = list(candidate_skills.intersection(required_skills))
        missing_skills = list(required_skills - candidate_skills)

        if required_skills:
            skills_score = (len(matching_skills) / len(required_skills)) * 100
        else:
            skills_score = 50.0

        # Experience score
        candidate_exp = candidate_data.get('experience_years', 0)
        required_exp = job_info.get('experience_required', 0)

        if required_exp == 0:
            experience_score = 100.0
        elif candidate_exp >= required_exp:
            experience_score = 100.0
        else:
            experience_score = (candidate_exp / required_exp) * 100

        # URL bonus
        urls = candidate_data.get('urls', [])
        url_bonus = min(len(urls) * 5, 15)  # Max 15% bonus

        # Final score
        final_score = min(
            (skills_score * 0.5) + (experience_score * 0.35) + (url_bonus * 0.15),
            100.0
        )

        return {
            'skills_score': skills_score,
            'experience_score': experience_score,
            'url_bonus': url_bonus,
            'final_score': final_score,
            'matching_skills': matching_skills,
            'missing_skills': missing_skills
        }

    def _generate_recommendations(self, score: float) -> List[str]:
        """Generate recommendations based on score"""
        recommendations = []

        if score >= 80:
            recommendations.append("HIGHLY RECOMMENDED - Excellent match with strong qualifications")
        elif score >= 65:
            recommendations.append("RECOMMENDED - Good match with solid potential")
        elif score >= 50:
            recommendations.append("CONSIDER - Moderate match, review carefully")
        else:
            recommendations.append("NOT RECOMMENDED - Significant gaps present")

        return recommendations

    def _generate_reports(self, results: Dict[str, Any]):
        """Generate comprehensive reports"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # JSON report
        json_file = self.output_dir / f"enhanced_results_{timestamp}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)

        # Summary report
        summary_file = self.output_dir / f"enhanced_summary_{timestamp}.txt"
        self._generate_summary_report(results, summary_file)

        logger.info(f"Reports generated: {json_file.name}, {summary_file.name}")

    def _generate_summary_report(self, results: Dict[str, Any], output_file: Path):
        """Generate text summary report"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("ENHANCED ULTIMATE CV MATCHER - ANALYSIS RESULTS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Jobs Analyzed: {len(results)}\n")
            f.write(
                f"LLM Integration: {'Active' if len(self.llm_client.available_providers) > 0 else 'Fallback mode'}\n\n")

            for job_path, job_data in results.items():
                job_info = job_data["job_info"]
                matches = job_data["matches"]

                f.write(f"\nJOB: {job_info['job_title']}\n")
                f.write("=" * 50 + "\n")
                f.write(f"File: {job_info['file_name']}\n")
                f.write(f"Required Skills: {', '.join(job_info['required_skills'])}\n")
                f.write(f"Experience Required: {job_info['experience_required']} years\n")
                f.write(f"Total Candidates: {len(matches)}\n\n")

                if matches:
                    f.write("TOP 5 CANDIDATES:\n")
                    f.write("-" * 40 + "\n")

                    for i, match in enumerate(matches[:5], 1):
                        f.write(f"{i}. {match['candidate_name']} - {match['final_score']:.1f}%\n")
                        f.write(f"   Email: {match['email']}\n")
                        f.write(f"   Experience: {match['experience_years']} years\n")
                        f.write(f"   Skills Match: {match['skills_score']:.1f}%\n")
                        f.write(f"   URL Bonus: +{match['url_bonus']:.1f}%\n")
                        f.write(f"   Key Skills: {', '.join(match['matching_skills'][:5])}\n")
                        f.write(f"   LLM Analysis: {match['llm_analysis'][:100]}...\n")
                        f.write("\n")

                f.write("\n")

    def _display_console_summary(self, results: Dict[str, Any]):
        """Display summary in console"""
        print("\n" + "=" * 80)
        print("ENHANCED ULTIMATE CV MATCHER - ANALYSIS COMPLETE")
        print("=" * 80)

        total_jobs = len(results)
        total_candidates = sum(len(job_data["matches"]) for job_data in results.values())
        llm_available = len(self.llm_client.available_providers) > 0

        print(f"\nAnalysis Summary:")
        print(f"  Jobs Processed: {total_jobs}")
        print(f"  CV-Job Combinations: {total_candidates}")
        print(f"  LLM Integration: {'✓ Active' if llm_available else '✗ Fallback mode'}")
        print(f"  Results Directory: {self.output_dir}")

        print(f"\nTop Matches by Job:")
        for job_path, job_data in results.items():
            job_info = job_data["job_info"]
            matches = job_data["matches"]

            print(f"\n🎯 {job_info['job_title']}")

            if matches:
                top_match = matches[0]
                print(f"   Best: {top_match['candidate_name']} ({top_match['final_score']:.1f}%)")

                high_scores = sum(1 for m in matches if m['final_score'] >= 75)
                print(f"   High Scorers (≥75%): {high_scores}/{len(matches)}")
            else:
                print("   No candidates processed")

        print(f"\n✅ Analysis complete! Check {self.output_dir} for detailed results.")


# Main execution functions
async def main():
    """Main function"""
    print("ENHANCED ULTIMATE CV MATCHER")
    print("=" * 50)
    print("Features:")
    print("- Advanced OCR with multiple engines")
    print("- URL extraction (LinkedIn, GitHub, Portfolio)")
    print("- LLM integration with fallback")
    print("- Web scraping for additional data")
    print("- Comprehensive scoring and analysis")
    print()

    # Check basic requirements
    if not any(DEPENDENCIES[dep] for dep in ['easyocr', 'paddleocr', 'tesseract']):
        print("❌ No OCR engines available!")
        print("Install at least one: pip install easyocr paddleocr pytesseract")
        return

    print(f"✅ System ready with enhanced features")

    # Initialize and run
    try:
        matcher = EnhancedUltimateCVMatcher()
        results = await matcher.run_analysis()

        if results:
            print("\n🎉 Analysis completed successfully!")
        else:
            print("\n❌ Analysis failed - check logs for details")

    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    asyncio.run(main())