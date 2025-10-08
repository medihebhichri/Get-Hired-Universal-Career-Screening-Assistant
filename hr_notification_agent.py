#!/usr/bin/env python3
"""
HR Notification Agent - Automatically identifies top candidates and notifies HR
Features:
- Analyzes CV matching results
- Identifies candidates above acceptance threshold
- Generates draft emails for HR review
- Sends notifications to HR team
- Logs all activities for compliance
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import asyncio

# Optional email imports - will work without them
EMAIL_AVAILABLE = False
try:
    import smtplib
    from email.mime.text import MIMEText
    from email.mime.multipart import MIMEMultipart

    EMAIL_AVAILABLE = True
    print("Email functionality available")
except ImportError:
    print("Email libraries not available - notifications will be saved to files only")
    smtplib = None

# Import your existing CV matcher components
try:
    from ultimate_cv_matcher import UltimateCVMatcher
    from rag_cv_matcher import RAGCVAnalyzer
except ImportError:
    print("Make sure ultimate_cv_matcher.py and rag_cv_matcher.py are in the same directory")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('hr_agent.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class CandidateNotification:
    """Represents a candidate notification"""
    candidate_name: str
    email: str
    phone: str
    score: float
    job_title: str
    file_path: str
    matching_skills: List[str]
    experience_years: float
    recommendation: str
    timestamp: str


@dataclass
class EmailConfig:
    """Email configuration for sending notifications"""
    smtp_server: str
    smtp_port: int
    username: str
    password: str
    sender_email: str
    sender_name: str
    hr_emails: List[str]


class HRNotificationAgent:
    """AI agent for HR notifications and candidate communication"""

    def __init__(self, config_file: str = "hr_config.json"):
        self.config_file = Path(config_file)
        self.email_config = None
        self.acceptance_threshold = 75.0  # Minimum score for acceptance
        self.notification_threshold = 65.0  # Minimum score for HR notification

        # Load configuration
        self.load_config()

        # Initialize CV matcher
        self.cv_matcher = None

    def load_config(self):
        """Load HR agent configuration"""
        if self.config_file.exists():
            try:
                with open(self.config_file, 'r') as f:
                    config = json.load(f)

                self.email_config = EmailConfig(**config.get('email', {}))
                self.acceptance_threshold = config.get('acceptance_threshold', 75.0)
                self.notification_threshold = config.get('notification_threshold', 65.0)

                logger.info("Configuration loaded successfully")
            except Exception as e:
                logger.error(f"Error loading config: {e}")
                self.create_default_config()
        else:
            self.create_default_config()

    def create_default_config(self):
        """Create default configuration file"""
        default_config = {
  "email": {
    "smtp_server": "smtp.gmail.com",
    "smtp_port": 587,
    "username": "iheb.hichri1313@gmail.com",
    "password": "nnhbttpkustxxjeu",
    "sender_email": "iheb.hichri1313@gmail.com",
    "sender_name": "HR Department",
    "hr_emails": ["iheb.hichri1313@gmail.com"]
  },
  "acceptance_threshold": 75.0,
  "notification_threshold": 65.0
}

        with open(self.config_file, 'w') as f:
            json.dump(default_config, f, indent=2)

        logger.info(f"Default configuration created at {self.config_file}")
        print(f"\n⚠️  Please edit {self.config_file} with your actual email settings")

    async def analyze_candidates(self, results_file: str) -> List[CandidateNotification]:
        """Analyze CV matching results and identify top candidates"""
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                results = json.load(f)

            notifications = []

            for job_path, job_data in results.items():
                job_title = job_data['job_info']['job_title']
                candidates = job_data['matches']

                for candidate in candidates:
                    score = candidate.get('final_score', 0)

                    # Only process candidates above notification threshold
                    if score >= self.notification_threshold:
                        notification = CandidateNotification(
                            candidate_name=candidate['candidate_name'],
                            email=candidate['email'],
                            phone=candidate['phone'],
                            score=score,
                            job_title=job_title,
                            file_path=candidate['file_name'],
                            matching_skills=candidate.get('matching_skills', []),
                            experience_years=candidate['experience_years'],
                            recommendation=self._generate_recommendation(score),
                            timestamp=datetime.now().isoformat()
                        )
                        notifications.append(notification)

            return notifications

        except Exception as e:
            logger.error(f"Error analyzing candidates: {e}")
            return []

    def _generate_recommendation(self, score: float) -> str:
        """Generate recommendation based on score"""
        if score >= self.acceptance_threshold:
            return "ACCEPT - Schedule interview immediately"
        elif score >= 65.0:
            return "CONSIDER - Review manually and consider interview"
        elif score >= 50.0:
            return "MAYBE - Second review recommended"
        else:
            return "REJECT - Below minimum requirements"

    def generate_candidate_email_draft(self, candidate: CandidateNotification) -> str:
        """Generate draft acceptance email for candidate"""
        if candidate.score >= self.acceptance_threshold:
            template = f"""
Subject: Congratulations! Next Steps for {candidate.job_title} Position

Dear {candidate.candidate_name},

Thank you for your interest in the {candidate.job_title} position at our company. 

We are pleased to inform you that your application has been selected for the next stage of our recruitment process. Your qualifications and experience show an excellent match for this role.

Next Steps:
1. We would like to schedule an initial interview with our HR team
2. Please confirm your availability for the coming week
3. The interview will last approximately 45-60 minutes

We were particularly impressed by your experience with: {', '.join(candidate.matching_skills[:3])}

Please reply to this email with your preferred interview times (Monday-Friday, 9 AM - 5 PM).

We look forward to speaking with you soon!

Best regards,
HR Department
[Company Name]
[Contact Information]

---
This is a draft email. Please review and customize before sending.
"""
        else:
            template = f"""
Subject: Update on Your Application - {candidate.job_title} Position

Dear {candidate.candidate_name},

Thank you for your interest in the {candidate.job_title} position and for taking the time to submit your application.

We have carefully reviewed your qualifications and would like to discuss your background further. While your profile shows promise, we'd like to learn more about your experience to better assess the fit.

Would you be available for a brief phone screening to discuss your background and the role in more detail?

Please let us know your availability for a 30-minute call this week.

Best regards,
HR Department
[Company Name]

---
This is a draft email. Please review and customize before sending.
"""
        return template.strip()

    def generate_hr_notification(self, candidates: List[CandidateNotification]) -> str:
        """Generate HR notification email"""
        high_priority = [c for c in candidates if c.score >= self.acceptance_threshold]
        medium_priority = [c for c in candidates if 65.0 <= c.score < self.acceptance_threshold]

        html_content = f"""
<html>
<head>
    <style>
        body {{ font-family: Arial, sans-serif; }}
        .header {{ background-color: #f4f4f4; padding: 10px; }}
        .candidate {{ border: 1px solid #ddd; margin: 10px 0; padding: 10px; }}
        .high-priority {{ border-left: 5px solid #28a745; }}
        .medium-priority {{ border-left: 5px solid #ffc107; }}
        .score {{ font-weight: bold; font-size: 18px; }}
        .accept {{ color: #28a745; }}
        .consider {{ color: #ffc107; }}
    </style>
</head>
<body>
    <div class="header">
        <h2>CV Matching Results - Action Required</h2>
        <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>

    <h3>Summary</h3>
    <ul>
        <li><strong>High Priority Candidates (>=75%):</strong> {len(high_priority)}</li>
        <li><strong>Medium Priority Candidates (65-74%):</strong> {len(medium_priority)}</li>
        <li><strong>Total Candidates to Review:</strong> {len(candidates)}</li>
    </ul>
"""

        if high_priority:
            html_content += """
    <h3>HIGH PRIORITY - Immediate Action Required</h3>
"""
            for candidate in high_priority:
                html_content += f"""
    <div class="candidate high-priority">
        <h4>{candidate.candidate_name} - {candidate.job_title}</h4>
        <p class="score accept">Score: {candidate.score:.1f}%</p>
        <p><strong>Email:</strong> {candidate.email}</p>
        <p><strong>Phone:</strong> {candidate.phone}</p>
        <p><strong>Experience:</strong> {candidate.experience_years} years</p>
        <p><strong>Key Skills:</strong> {', '.join(candidate.matching_skills[:5])}</p>
        <p><strong>Recommendation:</strong> {candidate.recommendation}</p>
        <p><strong>File:</strong> {candidate.file_path}</p>
    </div>
"""

        if medium_priority:
            html_content += """
    <h3>MEDIUM PRIORITY - Review Required</h3>
"""
            for candidate in medium_priority:
                html_content += f"""
    <div class="candidate medium-priority">
        <h4>{candidate.candidate_name} - {candidate.job_title}</h4>
        <p class="score consider">Score: {candidate.score:.1f}%</p>
        <p><strong>Email:</strong> {candidate.email}</p>
        <p><strong>Phone:</strong> {candidate.phone}</p>
        <p><strong>Experience:</strong> {candidate.experience_years} years</p>
        <p><strong>Key Skills:</strong> {', '.join(candidate.matching_skills[:5])}</p>
        <p><strong>Recommendation:</strong> {candidate.recommendation}</p>
        <p><strong>File:</strong> {candidate.file_path}</p>
    </div>
"""

        html_content += """
    <hr>
    <p><em>This notification was generated automatically by the HR AI Agent.</em></p>
    <p><em>Please review all candidates manually before making final decisions.</em></p>
</body>
</html>
"""
        return html_content

    def send_hr_notification(self, candidates: List[CandidateNotification]) -> bool:
        """Send notification to HR team or save to file if email not available"""
        if not candidates:
            return False

        # Generate HTML content
        html_content = self.generate_hr_notification(candidates)

        # If email is available and configured, try to send
        if EMAIL_AVAILABLE and self.email_config:
            try:
                # Create message
                msg = MIMEMultipart('alternative')
                msg['Subject'] = f"CV Matching Alert - {len(candidates)} Candidates Require Review"
                msg['From'] = f"{self.email_config.sender_name} <{self.email_config.sender_email}>"
                msg['To'] = ', '.join(self.email_config.hr_emails)

                # Attach HTML content
                html_part = MIMEText(html_content, 'html')
                msg.attach(html_part)

                # Send email
                with smtplib.SMTP(self.email_config.smtp_server, self.email_config.smtp_port) as server:
                    server.starttls()
                    server.login(self.email_config.username, self.email_config.password)
                    server.send_message(msg)

                logger.info(f"HR notification sent successfully to {len(self.email_config.hr_emails)} recipients")
                return True

            except Exception as e:
                logger.error(f"Failed to send HR notification: {e}")
                # Fall through to save file instead

        # Save to file if email failed or not available
        return self._save_hr_notification_to_file(html_content, candidates)

    def _save_hr_notification_to_file(self, html_content: str, candidates: List[CandidateNotification]) -> bool:
        """Save HR notification to file when email is not available"""
        try:
            notifications_dir = Path("hr_notifications")
            notifications_dir.mkdir(exist_ok=True)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"hr_notification_{timestamp}.html"

            file_path = notifications_dir / filename
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(html_content)

            logger.info(f"HR notification saved to file: {file_path}")

            # Also create a simple text summary
            summary_file = notifications_dir / f"summary_{timestamp}.txt"
            with open(summary_file, 'w', encoding='utf-8') as f:
                f.write(f"HR NOTIFICATION SUMMARY\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Total candidates: {len(candidates)}\n\n")

                for i, candidate in enumerate(candidates, 1):
                    f.write(f"{i}. {candidate.candidate_name}\n")
                    f.write(f"   Score: {candidate.score:.1f}%\n")
                    f.write(f"   Email: {candidate.email}\n")
                    f.write(f"   Job: {candidate.job_title}\n")
                    f.write(f"   Recommendation: {candidate.recommendation}\n\n")

            print(f"\nHR notification saved to: {file_path}")
            print(f"Summary saved to: {summary_file}")
            return True

        except Exception as e:
            logger.error(f"Failed to save HR notification: {e}")
            return False

    def save_candidate_drafts(self, candidates: List[CandidateNotification], output_dir: str = "email_drafts"):
        """Save email drafts for each candidate"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        for candidate in candidates:
            if candidate.score >= self.notification_threshold:
                draft = self.generate_candidate_email_draft(candidate)

                # Create safe filename
                safe_name = "".join(c for c in candidate.candidate_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
                filename = f"{safe_name}_{candidate.score:.0f}pct_{datetime.now().strftime('%Y%m%d')}.txt"

                draft_file = output_path / filename
                with open(draft_file, 'w', encoding='utf-8') as f:
                    f.write(draft)

                logger.info(f"Draft saved for {candidate.candidate_name}: {draft_file}")

    async def process_latest_results(self, results_directory: str = "batch_results"):
        """Process the latest CV matching results"""
        results_dir = Path(results_directory)

        if not results_dir.exists():
            logger.error(f"Results directory not found: {results_directory}")
            return

        # Find the latest results file
        json_files = list(results_dir.glob("*results*.json"))
        if not json_files:
            logger.error("No results files found")
            return

        latest_file = max(json_files, key=os.path.getctime)
        logger.info(f"Processing latest results: {latest_file}")

        # Analyze candidates
        candidates = await self.analyze_candidates(str(latest_file))

        if not candidates:
            logger.info("No candidates found above notification threshold")
            return

        logger.info(f"Found {len(candidates)} candidates for review")

        # Save email drafts
        self.save_candidate_drafts(candidates)

        # Send HR notification
        success = self.send_hr_notification(candidates)

        if success:
            logger.info("HR team has been notified successfully")
        else:
            logger.warning("Failed to send HR notification - check email configuration")

        # Log summary
        high_priority = len([c for c in candidates if c.score >= self.acceptance_threshold])
        logger.info(
            f"Summary: {high_priority} high priority, {len(candidates) - high_priority} medium priority candidates")

    def run_interactive_mode(self):
        """Run interactive mode for testing"""
        print("\nHR Notification Agent - Interactive Mode")
        print("=" * 50)

        print(f"Email configured: {'Yes' if self.email_config else 'No'}")
        print(f"Acceptance threshold: {self.acceptance_threshold}%")
        print(f"Notification threshold: {self.notification_threshold}%")

        while True:
            print(f"\nOptions:")
            print(f"1. Process latest CV results")
            print(f"2. Test email configuration")
            print(f"3. View configuration")
            print(f"4. Exit")

            choice = input("\nEnter choice (1-4): ").strip()

            if choice == "1":
                asyncio.run(self.process_latest_results())
            elif choice == "2":
                self.test_email_config()
            elif choice == "3":
                self.show_config()
            elif choice == "4":
                print("Goodbye!")
                break
            else:
                print("Invalid choice")

    def test_email_config(self):
        """Test email configuration"""
        if not EMAIL_AVAILABLE:
            print("Email libraries not available. Install with: pip install email")
            return

        if not self.email_config:
            print("Email not configured. Please edit hr_config.json")
            return

        try:
            with smtplib.SMTP(self.email_config.smtp_server, self.email_config.smtp_port) as server:
                server.starttls()
                server.login(self.email_config.username, self.email_config.password)
                print("Email configuration is valid")
        except Exception as e:
            print(f"Email configuration error: {e}")

    def show_config(self):
        """Show current configuration"""
        print(f"\n📋 Current Configuration:")
        print(f"   Acceptance threshold: {self.acceptance_threshold}%")
        print(f"   Notification threshold: {self.notification_threshold}%")

        if self.email_config:
            print(f"   SMTP server: {self.email_config.smtp_server}")
            print(f"   Sender: {self.email_config.sender_name}")
            print(f"   HR emails: {len(self.email_config.hr_emails)} configured")
        else:
            print(f"   Email: Not configured")


async def main():
    """Main function"""
    agent = HRNotificationAgent()

    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == "auto":
            # Automatic mode - process latest results
            await agent.process_latest_results()
        elif sys.argv[1] == "test":
            # Test mode
            agent.test_email_config()
    else:
        # Interactive mode
        agent.run_interactive_mode()


if __name__ == "__main__":
    asyncio.run(main())