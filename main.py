#!/usr/bin/env python3
"""
Enhanced FastAPI Backend with Email Notifications - Fixed Version
Path: main.py
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, status, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session, relationship
from pydantic import BaseModel, EmailStr
from typing import List, Optional, Dict, Any
import os
import json
import uuid
import shutil
import hashlib
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta
from pathlib import Path
import asyncio
import logging
import sys

# Import LLM client from ultimate_cv_matcher
try:
    from ultimate_cv_matcher import LLMClient, EnhancedDocumentProcessor

    LLM_AVAILABLE = True
    print("✓ LLM integration available")
except ImportError:
    LLM_AVAILABLE = False
    print("✗ LLM integration not available - using mock analysis")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database setup
SQLALCHEMY_DATABASE_URL = "sqlite:///./cv_matching.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Create directories
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
(UPLOAD_DIR / "cvs").mkdir(exist_ok=True)
(UPLOAD_DIR / "jobs").mkdir(exist_ok=True)


# Email Configuration
class EmailConfig:
    def __init__(self):
        self.smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.sender_email = os.getenv("SENDER_EMAIL", "")
        self.sender_password = os.getenv("SENDER_PASSWORD", "")
        self.sender_name = os.getenv("SENDER_NAME", "CV Matching Platform")
        self.company_name = os.getenv("COMPANY_NAME", "Tech Solutions Inc.")

        # Load from config file if exists
        config_file = Path("hr_config.json")
        if config_file.exists():
            try:
                with open(config_file, 'r') as f:
                    config_data = json.load(f)
                email_config = config_data.get("email", {})

                self.smtp_server = email_config.get("smtp_server", self.smtp_server)
                self.smtp_port = email_config.get("smtp_port", self.smtp_port)
                self.sender_email = email_config.get("sender_email", self.sender_email)
                self.sender_password = email_config.get("password", self.sender_password)
                self.sender_name = email_config.get("sender_name", self.sender_name)
                self.company_name = email_config.get("company_name", self.company_name)
            except Exception as e:
                logger.warning(f"Could not load email config: {e}")

    def is_configured(self):
        return bool(self.sender_email and self.sender_password)


# Global email config
email_config = EmailConfig()


# Email Templates
def get_application_received_template(candidate_name: str, job_title: str, company_name: str) -> str:
    return f"""
    <html>
    <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
        <div style="max-width: 600px; margin: 0 auto; padding: 20px;">
            <div style="background: linear-gradient(135deg, #667eea, #764ba2); color: white; padding: 30px; border-radius: 10px; text-align: center;">
                <h1 style="margin: 0;">Application Received!</h1>
            </div>

            <div style="padding: 30px; background: #f9f9f9; margin-top: 20px; border-radius: 10px;">
                <h2>Dear {candidate_name},</h2>

                <p>Thank you for your application to the <strong>{job_title}</strong> position at <strong>{company_name}</strong>.</p>

                <p>We have successfully received your application and our AI-powered matching system is currently analyzing your CV. You will receive an update on your application status within 2-3 business days.</p>

                <div style="background: white; padding: 20px; border-left: 4px solid #667eea; margin: 20px 0;">
                    <h3>What happens next?</h3>
                    <ul>
                        <li>AI analysis of your CV (completed automatically)</li>
                        <li>HR team review of your qualifications</li>
                        <li>You'll be notified of the outcome via email</li>
                    </ul>
                </div>

                <p>Best regards,<br>
                <strong>{company_name} HR Team</strong></p>
            </div>

            <div style="text-align: center; margin-top: 20px; color: #666; font-size: 12px;">
                <p>This is an automated message from our CV Matching Platform.</p>
            </div>
        </div>
    </body>
    </html>
    """


def get_status_update_template(candidate_name: str, job_title: str, status: str, company_name: str,
                               ai_score: Optional[float] = None) -> str:
    status_messages = {
        "reviewing": {
            "subject": "Application Under Review",
            "title": "Your Application is Under Review",
            "message": "Great news! Your application has progressed to the review stage. Our HR team is currently evaluating your qualifications.",
            "color": "#ffc107"
        },
        "shortlisted": {
            "subject": "You've Been Shortlisted!",
            "title": "Congratulations! You've Been Shortlisted",
            "message": "Excellent news! You have been shortlisted for the interview process. Our team will contact you soon to schedule your interview.",
            "color": "#28a745"
        },
        "hired": {
            "subject": "Welcome to the Team!",
            "title": "Congratulations! You're Hired!",
            "message": "We are thrilled to offer you the position! Our HR team will contact you with next steps and onboarding information.",
            "color": "#28a745"
        },
        "rejected": {
            "subject": "Application Update",
            "title": "Application Status Update",
            "message": "Thank you for your interest in our company. While your qualifications are impressive, we have decided to move forward with other candidates for this specific role. We encourage you to apply for future positions that match your skills.",
            "color": "#dc3545"
        }
    }

    status_info = status_messages.get(status, status_messages["reviewing"])

    ai_score_section = ""
    if ai_score and ai_score > 0:
        score_color = "#28a745" if ai_score >= 75 else "#ffc107" if ai_score >= 50 else "#dc3545"
        ai_score_section = f"""
        <div style="background: white; padding: 20px; border-left: 4px solid {score_color}; margin: 20px 0;">
            <h3>AI Matching Score</h3>
            <p>Your profile scored <strong style="color: {score_color};">{ai_score:.1f}%</strong> compatibility with this position based on our AI analysis.</p>
        </div>
        """

    return f"""
    <html>
    <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
        <div style="max-width: 600px; margin: 0 auto; padding: 20px;">
            <div style="background: {status_info['color']}; color: white; padding: 30px; border-radius: 10px; text-align: center;">
                <h1 style="margin: 0;">{status_info['title']}</h1>
            </div>

            <div style="padding: 30px; background: #f9f9f9; margin-top: 20px; border-radius: 10px;">
                <h2>Dear {candidate_name},</h2>

                <p>We have an update regarding your application for the <strong>{job_title}</strong> position at <strong>{company_name}</strong>.</p>

                <p>{status_info['message']}</p>

                {ai_score_section}

                <p>Thank you for your interest in joining our team.</p>

                <p>Best regards,<br>
                <strong>{company_name} HR Team</strong></p>
            </div>

            <div style="text-align: center; margin-top: 20px; color: #666; font-size: 12px;">
                <p>This is an automated message from our CV Matching Platform.</p>
            </div>
        </div>
    </body>
    </html>
    """


# Email Service
class EmailService:
    def __init__(self, config: EmailConfig):
        self.config = config

    async def send_email(self, to_email: str, subject: str, html_content: str) -> bool:
        if not self.config.is_configured():
            logger.warning("Email not configured - skipping email send")
            return False

        try:
            message = MIMEMultipart("alternative")
            message["Subject"] = subject
            message["From"] = f"{self.config.sender_name} <{self.config.sender_email}>"
            message["To"] = to_email

            html_part = MIMEText(html_content, "html")
            message.attach(html_part)

            context = ssl.create_default_context()
            with smtplib.SMTP(self.config.smtp_server, self.config.smtp_port) as server:
                server.starttls(context=context)
                server.login(self.config.sender_email, self.config.sender_password)
                server.sendmail(self.config.sender_email, to_email, message.as_string())

            logger.info(f"Email sent successfully to {to_email}")
            return True

        except Exception as e:
            logger.error(f"Failed to send email to {to_email}: {e}")
            return False

    async def send_application_received(self, candidate_name: str, candidate_email: str, job_title: str) -> bool:
        subject = f"Application Received - {job_title}"
        html_content = get_application_received_template(candidate_name, job_title, self.config.company_name)
        return await self.send_email(candidate_email, subject, html_content)

    async def send_status_update(self, candidate_name: str, candidate_email: str, job_title: str,
                                 status: str, ai_score: float = None) -> bool:
        status_messages = {
            "reviewing": f"Application Under Review - {job_title}",
            "shortlisted": f"You've Been Shortlisted! - {job_title}",
            "hired": f"Welcome to the Team! - {job_title}",
            "rejected": f"Application Update - {job_title}"
        }

        subject = status_messages.get(status, f"Application Update - {job_title}")
        html_content = get_status_update_template(candidate_name, job_title, status, self.config.company_name, ai_score)
        return await self.send_email(candidate_email, subject, html_content)


# Global email service
email_service = EmailService(email_config)

# Initialize LLM client if available
llm_client = None
doc_processor = None

if LLM_AVAILABLE:
    try:
        llm_client = LLMClient()
        doc_processor = EnhancedDocumentProcessor()
        logger.info(f"LLM client initialized with {len(llm_client.available_providers)} providers")
    except Exception as e:
        logger.error(f"LLM client initialization failed: {e}")
        LLM_AVAILABLE = False
        llm_client = None
        doc_processor = None


# Database Models
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    full_name = Column(String, nullable=False)
    user_type = Column(String, nullable=False)  # 'hr' or 'jobseeker'
    password_hash = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=True)

    # Relationships
    job_postings = relationship("JobPosting", back_populates="posted_by_user")
    applications = relationship("Application", back_populates="applicant")


class JobPosting(Base):
    __tablename__ = "job_postings"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    description = Column(Text, nullable=False)
    required_skills = Column(Text)  # JSON string
    experience_required = Column(Float, default=0.0)
    salary_range = Column(String)
    location = Column(String)
    employment_type = Column(String)  # full-time, part-time, contract
    posted_by = Column(Integer, ForeignKey("users.id"))
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    application_deadline = Column(DateTime)

    # Relationships
    posted_by_user = relationship("User", back_populates="job_postings")
    applications = relationship("Application", back_populates="job")


class Application(Base):
    __tablename__ = "applications"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(Integer, ForeignKey("job_postings.id"))
    applicant_id = Column(Integer, ForeignKey("users.id"))
    cv_file_path = Column(String, nullable=False)
    cover_letter = Column(Text)
    status = Column(String, default="submitted")  # submitted, reviewing, shortlisted, rejected, hired
    applied_at = Column(DateTime, default=datetime.utcnow)

    # AI Analysis Results
    ai_score = Column(Float)
    skills_match_score = Column(Float)
    experience_match_score = Column(Float)
    rag_enhanced_score = Column(Float)
    analysis_results = Column(Text)  # JSON string
    hr_notes = Column(Text)

    # Email tracking
    email_sent_application = Column(Boolean, default=False)
    email_sent_status = Column(Boolean, default=False)

    # Relationships
    job = relationship("JobPosting", back_populates="applications")
    applicant = relationship("User", back_populates="applications")


# Create tables
Base.metadata.create_all(bind=engine)
logger.info("Database tables created successfully")


# Pydantic Models
class UserCreate(BaseModel):
    email: EmailStr
    full_name: str
    password: str
    user_type: str


class LoginRequest(BaseModel):
    email: str
    password: str


class UserResponse(BaseModel):
    id: int
    email: str
    full_name: str
    user_type: str
    created_at: datetime
    is_active: bool

    class Config:
        from_attributes = True


class JobPostingCreate(BaseModel):
    title: str
    description: str
    required_skills: List[str]
    experience_required: float = 0.0
    salary_range: Optional[str] = None
    location: Optional[str] = None
    employment_type: str = "full-time"
    application_deadline: Optional[datetime] = None


class JobPostingResponse(BaseModel):
    id: int
    title: str
    description: str
    required_skills: List[str]
    experience_required: float
    salary_range: Optional[str]
    location: Optional[str]
    employment_type: str
    created_at: datetime
    updated_at: datetime
    is_active: bool
    application_deadline: Optional[datetime]
    posted_by_user: UserResponse

    class Config:
        from_attributes = True


# FastAPI app
app = FastAPI(
    title="CV Matching Platform API with Email Notifications",
    description="Backend API for CV matching platform with automated email notifications",
    version="1.1.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer(auto_error=False)


# Database dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Utility functions
def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str, hash_value: str) -> bool:
    return hash_password(password) == hash_value


def get_user_from_token(token: str, db: Session) -> Optional[User]:
    """Extract user from token - simplified for demo"""
    try:
        # Simple token format: token_USER_ID_uuid
        parts = token.split("_")
        if len(parts) >= 2:
            user_id = int(parts[1])
            user = db.query(User).filter(User.id == user_id).first()
            return user
    except:
        pass
    return None


# Background task for sending emails
async def send_application_email(candidate_name: str, candidate_email: str, job_title: str):
    """Background task to send application received email"""
    await email_service.send_application_received(candidate_name, candidate_email, job_title)


async def send_status_update_email(candidate_name: str, candidate_email: str, job_title: str,
                                   status: str, ai_score: float = None):
    """Background task to send status update email"""
    await email_service.send_status_update(candidate_name, candidate_email, job_title, status, ai_score)


# Import LLM client from ultimate_cv_matcher
try:
    from ultimate_cv_matcher import LLMClient, EnhancedDocumentProcessor

    LLM_AVAILABLE = True
    print("LLM integration available")
except ImportError:
    LLM_AVAILABLE = False
    print("LLM integration not available - using mock analysis")

# Initialize LLM client if available
llm_client = None
doc_processor = None

if LLM_AVAILABLE:
    try:
        llm_client = LLMClient()
        doc_processor = EnhancedDocumentProcessor()
        print(f"LLM client initialized with {len(llm_client.available_providers)} providers")
    except Exception as e:
        print(f"LLM client initialization failed: {e}")
        LLM_AVAILABLE = False


# Enhanced CV analysis function with real LLM integration
async def analyze_cv_job_match(cv_file_path: str, job_description: str, candidate_name: str = "Unknown") -> Dict[
    str, Any]:
    """Enhanced CV analysis with real LLM integration"""

    if LLM_AVAILABLE and llm_client and doc_processor:
        try:
            # Extract text from CV
            text, confidence, method = doc_processor.extract_text(cv_file_path)

            if not text.startswith("Error:"):
                # Extract candidate information
                candidate_data = {
                    "name": candidate_name,
                    "experience_years": _extract_experience_from_text(text),
                    "skills": _extract_skills_from_text(text),
                    "urls": []
                }

                # Get LLM analysis
                llm_analysis = await llm_client.analyze_candidate(candidate_data, job_description)

                # Calculate scores based on content
                base_score = _calculate_cv_score(text, job_description)

                return {
                    "ai_score": base_score,
                    "skills_match_score": base_score * 0.9,
                    "experience_match_score": base_score * 1.1,
                    "rag_enhanced_score": min(base_score * 1.05, 100),
                    "matching_skills": _get_matching_skills(text, job_description),
                    "missing_skills": _get_missing_skills(text, job_description),
                    "recommendations": _generate_recommendations(base_score, llm_analysis),
                    "confidence": min(base_score / 100.0, 0.95),
                    "candidate_name": candidate_name,
                    "llm_analysis": llm_analysis,
                    "email": _extract_email_from_text(text),
                    "phone": _extract_phone_from_text(text),
                    "experience_years": candidate_data["experience_years"]
                }
        except Exception as e:
            logger.error(f"LLM analysis failed: {e}")

    # Fallback to mock analysis
    return _mock_cv_analysis(cv_file_path, candidate_name)


def _extract_experience_from_text(text: str) -> float:
    """Extract years of experience from CV text"""
    import re
    patterns = [
        r'(\d+)\s*(?:\+)?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)',
        r'(\d+)\s*(?:\+)?\s*(?:years?|yrs?)'
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text.lower())
        if matches:
            return float(max(matches))
    return 0.0


def _extract_skills_from_text(text: str) -> list:
    """Extract skills from CV text"""
    skills_db = [
        "python", "java", "javascript", "typescript", "react", "angular", "vue",
        "machine learning", "data science", "tensorflow", "pytorch", "pandas",
        "docker", "kubernetes", "aws", "azure", "sql", "mongodb"
    ]

    text_lower = text.lower()
    return [skill for skill in skills_db if skill in text_lower]


def _extract_email_from_text(text: str) -> str:
    """Extract email from CV text"""
    import re
    pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    matches = re.findall(pattern, text)
    return matches[0] if matches else ""


def _extract_phone_from_text(text: str) -> str:
    """Extract phone from CV text"""
    import re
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


def _calculate_cv_score(cv_text: str, job_description: str) -> float:
    """Calculate CV score based on content analysis"""
    cv_words = set(cv_text.lower().split())
    job_words = set(job_description.lower().split())

    # Remove common words
    stop_words = {"the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
    cv_words -= stop_words
    job_words -= stop_words

    if not job_words:
        return 50.0

    overlap = len(cv_words.intersection(job_words))
    score = (overlap / len(job_words)) * 100

    return min(max(score, 30.0), 95.0)  # Keep score between 30-95


def _get_matching_skills(cv_text: str, job_description: str) -> list:
    """Get matching skills between CV and job"""
    skills_db = [
        "python", "java", "javascript", "react", "angular", "vue",
        "machine learning", "data science", "tensorflow", "pytorch",
        "docker", "kubernetes", "aws", "azure", "sql", "mongodb"
    ]

    cv_lower = cv_text.lower()
    job_lower = job_description.lower()

    cv_skills = [skill for skill in skills_db if skill in cv_lower]
    job_skills = [skill for skill in skills_db if skill in job_lower]

    return list(set(cv_skills).intersection(set(job_skills)))


def _get_missing_skills(cv_text: str, job_description: str) -> list:
    """Get missing skills from CV compared to job"""
    skills_db = [
        "python", "java", "javascript", "react", "angular", "vue",
        "machine learning", "data science", "tensorflow", "pytorch",
        "docker", "kubernetes", "aws", "azure", "sql", "mongodb"
    ]

    cv_lower = cv_text.lower()
    job_lower = job_description.lower()

    cv_skills = set([skill for skill in skills_db if skill in cv_lower])
    job_skills = set([skill for skill in skills_db if skill in job_lower])

    return list(job_skills - cv_skills)


def _generate_recommendations(score: float, llm_analysis: str) -> list:
    """Generate recommendations based on score and LLM analysis"""
    recommendations = []

    if score >= 80:
        recommendations.append("HIGHLY RECOMMENDED - Excellent match based on AI analysis")
    elif score >= 65:
        recommendations.append("RECOMMENDED - Good candidate with solid qualifications")
    elif score >= 50:
        recommendations.append("CONSIDER - Moderate match, review manually")
    else:
        recommendations.append("LOW MATCH - Significant gaps present")

    if "strong" in llm_analysis.lower() or "excellent" in llm_analysis.lower():
        recommendations.append("LLM analysis indicates strong candidate potential")
    elif "experience" in llm_analysis.lower():
        recommendations.append("Review experience level alignment based on LLM insights")

    return recommendations


def _mock_cv_analysis(cv_file_path: str, candidate_name: str) -> Dict[str, Any]:
    """Fallback mock analysis when LLM is not available"""
    import random

    base_score = random.uniform(60, 95)
    filename = os.path.basename(cv_file_path).lower()

    if any(keyword in filename for keyword in ['senior', 'engineer', 'ai', 'ml', 'data']):
        base_score = min(base_score + 10, 95)

    return {
        "ai_score": base_score,
        "skills_match_score": base_score * 0.9,
        "experience_match_score": base_score * 1.1,
        "rag_enhanced_score": base_score,
        "matching_skills": ["python", "machine learning"] if base_score > 70 else ["python"],
        "missing_skills": ["kubernetes", "aws"] if base_score < 80 else ["docker"],
        "recommendations": [
            "MOCK ANALYSIS - LLM not available",
            "HIGHLY RECOMMENDED" if base_score >= 80 else "CONSIDER"
        ],
        "confidence": min(base_score / 100.0, 0.95),
        "candidate_name": candidate_name,
        "llm_analysis": "Mock analysis - LLM integration not available",
        "email": "",
        "phone": "",
        "experience_years": random.randint(1, 8)
    }


# API Routes

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "CV Matching Platform API with Email Notifications",
        "status": "running",
        "version": "1.1.0",
        "email_configured": email_config.is_configured(),
        "documentation": "/docs"
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    llm_status = "disabled"
    if LLM_AVAILABLE and llm_client:
        if llm_client.current_provider:
            llm_status = f"active ({llm_client.current_provider})"
        else:
            llm_status = "available but no providers"

    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "database": "connected",
        "upload_dir": str(UPLOAD_DIR.absolute()),
        "email_configured": email_config.is_configured(),
        "llm_integration": llm_status,
        "llm_providers": len(llm_client.available_providers) if llm_client else 0
    }


# Authentication routes
@app.post("/api/register", response_model=UserResponse)
async def register_user(user: UserCreate, db: Session = Depends(get_db)):
    """Register a new user (HR or Job Seeker)"""
    try:
        existing_user = db.query(User).filter(User.email == user.email).first()
        if existing_user:
            raise HTTPException(status_code=400, detail="Email already registered")

        if user.user_type not in ["hr", "jobseeker"]:
            raise HTTPException(status_code=400, detail="Invalid user type")

        hashed_password = hash_password(user.password)
        db_user = User(
            email=user.email,
            full_name=user.full_name,
            user_type=user.user_type,
            password_hash=hashed_password
        )

        db.add(db_user)
        db.commit()
        db.refresh(db_user)

        logger.info(f"User registered: {user.email}")
        return db_user
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Registration error: {e}")
        raise HTTPException(status_code=500, detail="Registration failed")


@app.post("/api/login")
async def login_user(login_data: LoginRequest, db: Session = Depends(get_db)):
    """Login user and return token"""
    try:
        user = db.query(User).filter(User.email == login_data.email).first()

        if not user or not verify_password(login_data.password, user.password_hash):
            raise HTTPException(status_code=401, detail="Invalid email or password")

        if not user.is_active:
            raise HTTPException(status_code=401, detail="Account disabled")

        token = f"token_{user.id}_{uuid.uuid4()}"

        logger.info(f"User logged in: {user.email}")

        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": user.id,
                "email": user.email,
                "full_name": user.full_name,
                "user_type": user.user_type
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Login error: {e}")
        raise HTTPException(status_code=500, detail="Login failed")


# Enhanced job application route with email notifications
@app.post("/api/jobs/{job_id}/apply")
async def apply_to_job(
        job_id: int,
        background_tasks: BackgroundTasks,
        cv_file: UploadFile = File(...),
        credentials: HTTPAuthorizationCredentials = Depends(security),
        db: Session = Depends(get_db)
):
    """Apply to a job with CV upload - Enhanced with email notifications"""
    try:
        if not credentials:
            raise HTTPException(status_code=401, detail="Authorization required")

        user = get_user_from_token(credentials.credentials, db)
        if not user or user.user_type != "jobseeker":
            raise HTTPException(status_code=401, detail="Invalid token or not a job seeker")

        if not cv_file.filename:
            raise HTTPException(status_code=400, detail="No file provided")

        if cv_file.size and cv_file.size > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File too large (max 10MB)")

        allowed_extensions = ['.pdf', '.doc', '.docx', '.txt']
        file_ext = os.path.splitext(cv_file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            raise HTTPException(status_code=400, detail=f"File type not allowed. Use: {', '.join(allowed_extensions)}")

        job = db.query(JobPosting).filter(JobPosting.id == job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        if not job.is_active:
            raise HTTPException(status_code=400, detail="Job is no longer active")

        existing_app = db.query(Application).filter(
            Application.job_id == job_id,
            Application.applicant_id == user.id
        ).first()

        if existing_app:
            raise HTTPException(status_code=400, detail="You have already applied to this job")

        # Save CV file
        cv_filename = f"{uuid.uuid4()}_{cv_file.filename}"
        cv_path = UPLOAD_DIR / "cvs" / cv_filename

        content = await cv_file.read()
        with open(cv_path, "wb") as buffer:
            buffer.write(content)

        logger.info(f"Saved CV file: {cv_path} ({len(content)} bytes)")

        # Create application record
        application = Application(
            job_id=job_id,
            applicant_id=user.id,
            cv_file_path=str(cv_path),
            status="submitted"
        )

        db.add(application)
        db.commit()
        db.refresh(application)

        logger.info(f"Application created: ID {application.id}")

        # Send application received email in background
        background_tasks.add_task(
            send_application_email,
            user.full_name,
            user.email,
            job.title
        )

        # Mark email as sent
        application.email_sent_application = True

        # Perform AI analysis
        try:
            analysis_result = await analyze_cv_job_match(
                str(cv_path),
                job.description,
                user.full_name
            )

            application.ai_score = analysis_result.get("ai_score", 0.0)
            application.skills_match_score = analysis_result.get("skills_match_score", 0.0)
            application.experience_match_score = analysis_result.get("experience_match_score", 0.0)
            application.rag_enhanced_score = analysis_result.get("rag_enhanced_score", 0.0)
            application.analysis_results = json.dumps(analysis_result)

            # If high score, automatically send to reviewing status with email
            if application.ai_score >= 75:
                application.status = "reviewing"
                background_tasks.add_task(
                    send_status_update_email,
                    user.full_name,
                    user.email,
                    job.title,
                    "reviewing",
                    application.ai_score
                )
                application.email_sent_status = True

            db.commit()
            logger.info(f"AI analysis completed for application {application.id}")

        except Exception as analysis_error:
            logger.error(f"AI analysis failed: {analysis_error}")

        return {
            "message": "Application submitted successfully",
            "application_id": application.id,
            "ai_score": application.ai_score,
            "status": application.status,
            "analysis_completed": application.analysis_results is not None,
            "email_sent": email_config.is_configured()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Application submission error: {e}")
        raise HTTPException(status_code=500, detail=f"Error submitting application: {str(e)}")


# Enhanced status update route with email notifications
@app.put("/api/hr/applications/{application_id}/status")
async def update_application_status(
        application_id: int,
        status_data: dict,
        background_tasks: BackgroundTasks,
        db: Session = Depends(get_db)
):
    """Update application status - Enhanced with email notifications"""
    try:
        valid_statuses = ["submitted", "reviewing", "shortlisted", "rejected", "hired"]
        status = status_data.get("status")

        if status not in valid_statuses:
            raise HTTPException(status_code=400, detail="Invalid status")

        application = db.query(Application).filter(Application.id == application_id).first()
        if not application:
            raise HTTPException(status_code=404, detail="Application not found")

        old_status = application.status
        application.status = status

        if "hr_notes" in status_data:
            application.hr_notes = status_data["hr_notes"]

        # Get applicant and job info for email
        applicant = db.query(User).filter(User.id == application.applicant_id).first()
        job = db.query(JobPosting).filter(JobPosting.id == application.job_id).first()

        # Send email notification if status changed and email configured
        email_sent = False
        if old_status != status and applicant and job and email_config.is_configured():
            # Only send emails for certain status changes
            email_worthy_statuses = ["reviewing", "shortlisted", "rejected", "hired"]

            if status in email_worthy_statuses:
                background_tasks.add_task(
                    send_status_update_email,
                    applicant.full_name,
                    applicant.email,
                    job.title,
                    status,
                    application.ai_score
                )
                application.email_sent_status = True
                email_sent = True

        db.commit()

        return {
            "message": "Application status updated successfully",
            "new_status": status,
            "email_sent": email_sent
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating application status: {e}")
        raise HTTPException(status_code=500, detail="Error updating status")


# Job listings and management routes
@app.get("/api/jobs", response_model=List[JobPostingResponse])
async def get_available_jobs(skip: int = 0, limit: int = 20, db: Session = Depends(get_db)):
    """Get available job postings for job seekers"""
    try:
        jobs = db.query(JobPosting).filter(JobPosting.is_active == True).offset(skip).limit(limit).all()

        result = []
        for job in jobs:
            user = db.query(User).filter(User.id == job.posted_by).first()
            job_dict = {
                "id": job.id,
                "title": job.title,
                "description": job.description,
                "required_skills": json.loads(job.required_skills) if job.required_skills else [],
                "experience_required": job.experience_required,
                "salary_range": job.salary_range,
                "location": job.location,
                "employment_type": job.employment_type,
                "created_at": job.created_at,
                "updated_at": job.updated_at,
                "is_active": job.is_active,
                "application_deadline": job.application_deadline,
                "posted_by_user": user
            }
            result.append(job_dict)

        logger.info(f"Retrieved {len(result)} job postings")
        return result
    except Exception as e:
        logger.error(f"Error fetching jobs: {e}")
        raise HTTPException(status_code=500, detail="Error fetching job postings")


@app.get("/api/jobseeker/applications")
async def get_user_applications(
        credentials: HTTPAuthorizationCredentials = Depends(security),
        db: Session = Depends(get_db)
):
    """Get applications for current job seeker"""
    try:
        if not credentials:
            raise HTTPException(status_code=401, detail="Authorization required")

        user = get_user_from_token(credentials.credentials, db)
        if not user or user.user_type != "jobseeker":
            raise HTTPException(status_code=401, detail="Invalid token or not a job seeker")

        applications = db.query(Application).filter(Application.applicant_id == user.id).all()

        result = []
        for app in applications:
            job = db.query(JobPosting).filter(JobPosting.id == app.job_id).first()
            hr_user = db.query(User).filter(User.id == job.posted_by).first() if job else None

            result.append({
                "id": app.id,
                "job_id": app.job_id,
                "status": app.status,
                "applied_at": app.applied_at,
                "ai_score": app.ai_score,
                "skills_match_score": app.skills_match_score,
                "experience_match_score": app.experience_match_score,
                "rag_enhanced_score": app.rag_enhanced_score,
                "job": {
                    "id": job.id if job else 0,
                    "title": job.title if job else "Unknown Job",
                    "company": hr_user.full_name if hr_user else "Unknown Company"
                },
                "analysis_results": json.loads(app.analysis_results) if app.analysis_results else None,
                "email_notifications": {
                    "application_sent": app.email_sent_application,
                    "status_sent": app.email_sent_status
                }
            })

        logger.info(f"Retrieved {len(result)} applications for user {user.id}")
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching applications: {e}")
        raise HTTPException(status_code=500, detail="Error fetching applications")


@app.get("/api/hr/jobs")
async def get_hr_jobs(db: Session = Depends(get_db)):
    """Get all HR job postings"""
    try:
        jobs = db.query(JobPosting).all()

        result = []
        for job in jobs:
            user = db.query(User).filter(User.id == job.posted_by).first()
            job_dict = {
                "id": job.id,
                "title": job.title,
                "description": job.description,
                "required_skills": json.loads(job.required_skills) if job.required_skills else [],
                "experience_required": job.experience_required,
                "salary_range": job.salary_range,
                "location": job.location,
                "employment_type": job.employment_type,
                "created_at": job.created_at,
                "updated_at": job.updated_at,
                "is_active": job.is_active,
                "application_deadline": job.application_deadline,
                "posted_by_user": user
            }
            result.append(job_dict)

        return result

    except Exception as e:
        logger.error(f"Error fetching HR jobs: {e}")
        raise HTTPException(status_code=500, detail="Error fetching jobs")


@app.post("/api/hr/jobs")
async def create_job_posting(job: JobPostingCreate, db: Session = Depends(get_db)):
    """Create new job posting"""
    try:
        hr_user = db.query(User).filter(User.user_type == "hr").first()
        if not hr_user:
            hr_user = User(
                email="hr@demo.com",
                full_name="HR Manager",
                user_type="hr",
                password_hash=hash_password("demo123")
            )
            db.add(hr_user)
            db.commit()
            db.refresh(hr_user)

        db_job = JobPosting(
            title=job.title,
            description=job.description,
            required_skills=json.dumps(job.required_skills),
            experience_required=job.experience_required,
            salary_range=job.salary_range,
            location=job.location,
            employment_type=job.employment_type,
            application_deadline=job.application_deadline,
            posted_by=hr_user.id
        )

        db.add(db_job)
        db.commit()
        db.refresh(db_job)

        result = {
            "id": db_job.id,
            "title": db_job.title,
            "description": db_job.description,
            "required_skills": json.loads(db_job.required_skills),
            "experience_required": db_job.experience_required,
            "salary_range": db_job.salary_range,
            "location": db_job.location,
            "employment_type": db_job.employment_type,
            "created_at": db_job.created_at,
            "updated_at": db_job.updated_at,
            "is_active": db_job.is_active,
            "application_deadline": db_job.application_deadline,
            "posted_by_user": hr_user
        }

        logger.info(f"Job created successfully: {job.title}")
        return result

    except Exception as e:
        logger.error(f"Error creating job: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Error creating job posting")


@app.get("/api/hr/jobs/{job_id}/applications")
async def get_job_applications(job_id: int, db: Session = Depends(get_db)):
    """Get applications for a specific job"""
    try:
        job = db.query(JobPosting).filter(JobPosting.id == job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        applications = db.query(Application).filter(Application.job_id == job_id).all()

        result = []
        for app in applications:
            applicant = db.query(User).filter(User.id == app.applicant_id).first()

            result.append({
                "id": app.id,
                "job_id": app.job_id,
                "status": app.status,
                "applied_at": app.applied_at,
                "ai_score": app.ai_score,
                "skills_match_score": app.skills_match_score,
                "experience_match_score": app.experience_match_score,
                "rag_enhanced_score": app.rag_enhanced_score,
                "applicant": {
                    "id": applicant.id if applicant else 0,
                    "full_name": applicant.full_name if applicant else "Unknown",
                    "email": applicant.email if applicant else ""
                },
                "analysis_results": json.loads(app.analysis_results) if app.analysis_results else None,
                "email_notifications": {
                    "application_sent": app.email_sent_application,
                    "status_sent": app.email_sent_status
                }
            })

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching job applications: {e}")
        raise HTTPException(status_code=500, detail="Error fetching applications")


@app.get("/api/hr/analytics")
async def get_hr_analytics(db: Session = Depends(get_db)):
    """Get analytics for HR dashboard"""
    try:
        total_jobs = db.query(JobPosting).count()
        active_jobs = db.query(JobPosting).filter(JobPosting.is_active == True).count()
        total_applications = db.query(Application).count()
        pending_applications = db.query(Application).filter(Application.status == "submitted").count()

        # Get top applications (highest scoring)
        top_applications = db.query(Application).filter(
            Application.ai_score.isnot(None)
        ).order_by(Application.ai_score.desc()).limit(10).all()

        top_candidates = []
        for app in top_applications:
            applicant = db.query(User).filter(User.id == app.applicant_id).first()
            job = db.query(JobPosting).filter(JobPosting.id == app.job_id).first()

            if applicant and job:
                top_candidates.append({
                    "application_id": app.id,
                    "candidate_name": applicant.full_name,
                    "job_title": job.title,
                    "ai_score": app.ai_score,
                    "status": app.status,
                    "applied_date": app.applied_at.isoformat(),
                    "email_sent": app.email_sent_application
                })

        # Email statistics
        email_stats = {
            "total_emails_sent": db.query(Application).filter(
                (Application.email_sent_application == True) | (Application.email_sent_status == True)
            ).count(),
            "application_emails_sent": db.query(Application).filter(Application.email_sent_application == True).count(),
            "status_emails_sent": db.query(Application).filter(Application.email_sent_status == True).count(),
            "email_configured": email_config.is_configured()
        }

        return {
            "job_stats": {
                "total_jobs": total_jobs,
                "active_jobs": active_jobs
            },
            "application_stats": {
                "total_applications": total_applications,
                "pending_applications": pending_applications
            },
            "email_stats": email_stats,
            "top_candidates": top_candidates
        }
    except Exception as e:
        logger.error(f"Error fetching analytics: {e}")
        raise HTTPException(status_code=500, detail="Error fetching analytics")


# Email configuration endpoints
@app.get("/api/email/status")
async def get_email_status():
    """Get email configuration status"""
    return {
        "configured": email_config.is_configured(),
        "smtp_server": email_config.smtp_server,
        "sender_email": email_config.sender_email if email_config.sender_email else "Not configured",
        "company_name": email_config.company_name
    }


@app.post("/api/email/test")
async def test_email_configuration(test_email: str):
    """Test email configuration"""
    if not email_config.is_configured():
        raise HTTPException(status_code=400, detail="Email not configured")

    try:
        success = await email_service.send_email(
            test_email,
            "CV Matching Platform - Test Email",
            "<p>This is a test email from your CV Matching Platform. Email notifications are working correctly!</p>"
        )

        if success:
            return {"message": "Test email sent successfully", "sent_to": test_email}
        else:
            raise HTTPException(status_code=500, detail="Failed to send test email")

    except Exception as e:
        logger.error(f"Test email failed: {e}")
        raise HTTPException(status_code=500, detail=f"Email test failed: {str(e)}")


# Demo data endpoint
@app.post("/api/demo-data")
async def create_demo_data(db: Session = Depends(get_db)):
    """Create demo data for testing"""
    try:
        existing_hr = db.query(User).filter(User.email == "hr@demo.com").first()
        if existing_hr:
            return {"message": "Demo data already exists"}

        hr_user = User(
            email="hr@demo.com",
            full_name="HR Manager",
            user_type="hr",
            password_hash=hash_password("demo123")
        )

        jobseeker = User(
            email="jobseeker@demo.com",
            full_name="John Doe",
            user_type="jobseeker",
            password_hash=hash_password("demo123")
        )

        your_profile = User(
            email="iheb.hichri1313@gmail.com",
            full_name="MED IHEB HICHRI",
            user_type="jobseeker",
            password_hash=hash_password("demo123")
        )

        ahmed_profile = User(
            email="ahmed@gmail.com",
            full_name="Ahmed Hassan",
            user_type="jobseeker",
            password_hash=hash_password("demo123")
        )

        db.add_all([hr_user, jobseeker, your_profile, ahmed_profile])
        db.commit()
        db.refresh(hr_user)

        demo_jobs = [
            JobPosting(
                title="Senior AI/ML Engineer",
                description="We are seeking an experienced AI/ML Engineer with strong Python and machine learning skills. The ideal candidate will have experience with TensorFlow, PyTorch, and cloud platforms. You will work on cutting-edge projects in computer vision and natural language processing.",
                required_skills=json.dumps(
                    ["python", "machine learning", "tensorflow", "pytorch", "data science", "deep learning"]),
                experience_required=3.0,
                salary_range="$90,000 - $130,000",
                location="Remote",
                employment_type="full-time",
                posted_by=hr_user.id
            ),
            JobPosting(
                title="Senior Embedded Engineer",
                description="We need an experienced embedded systems engineer with expertise in C/C++, microcontrollers, and real-time systems. The role involves designing and developing embedded software for IoT devices.",
                required_skills=json.dumps(
                    ["c++", "embedded systems", "microcontrollers", "real-time systems", "digital design",
                     "electronics"]),
                experience_required=5.0,
                salary_range="$80,000 - $120,000",
                location="Tunisia",
                employment_type="full-time",
                posted_by=hr_user.id
            )
        ]

        db.add_all(demo_jobs)
        db.commit()

        logger.info("Demo data created successfully")
        return {
            "message": "Demo data created successfully",
            "jobs_created": len(demo_jobs),
            "users_created": 4,
            "email_configured": email_config.is_configured()
        }

    except Exception as e:
        logger.error(f"Error creating demo data: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Error creating demo data")


if __name__ == "__main__":
    import uvicorn

    # Create demo data on startup
    try:
        db = SessionLocal()
        existing_hr = db.query(User).filter(User.email == "hr@demo.com").first()
        if not existing_hr:
            print("Creating demo data...")
            import asyncio

            loop = asyncio.get_event_loop()
            loop.run_until_complete(create_demo_data(db=db))
        db.close()
    except Exception as e:
        print(f"Demo data creation failed: {e}")

    print("Starting Enhanced CV Matching Platform API...")
    print("Backend: http://localhost:8000")
    print("API Docs: http://localhost:8000/docs")
    print("Health Check: http://localhost:8000/api/health")
    print(f"Email Configured: {email_config.is_configured()}")
    print("\nDemo Accounts:")
    print("  HR: hr@demo.com / demo123")
    print("  Job Seeker: iheb.hichri1313@gmail.com / demo123")

    if not email_config.is_configured():
        print("\n⚠ EMAIL NOT CONFIGURED")
        print("To enable email notifications:")
        print("1. Set environment variables: SENDER_EMAIL, SENDER_PASSWORD")
        print("2. Or create hr_config.json with email settings")

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")