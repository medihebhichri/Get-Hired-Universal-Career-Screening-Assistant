# Save this as create_test_results.py
import json
import os
from pathlib import Path
from datetime import datetime

# Create batch_results directory
results_dir = Path("batch_results")
results_dir.mkdir(exist_ok=True)

# Sample results with your data as a high-scoring candidate
sample_results = {
    "sample_data/jobs/ai_ml_engineer_job.pdf": {
        "job_info": {
            "job_title": "AI/ML Engineer for Telecom Analytics",
            "file_name": "ai_ml_engineer_job.pdf",
            "required_skills": ["python", "machine learning", "tensorflow", "data science"],
            "description_preview": "Seeking experienced AI/ML Engineer..."
        },
        "matches": [
            {
                "candidate_name": "MED IHEB HICHRI",
                "email": "iheb.hichri1313@gmail.com",
                "phone": "+216 12 345 678",
                "experience_years": 4.0,
                "file_name": "Med_Iheb_Hichri_CV.pdf",
                "final_score": 85.2,
                "matching_skills": ["python", "machine learning", "tensorflow", "data science", "django"],
                "missing_skills": ["aws", "kubernetes"],
                "recommendations": ["HIGHLY RECOMMENDED - Strong match"],
                "analysis_type": "enhanced_rag"
            },
            {
                "candidate_name": "Sarah Johnson",
                "email": "sarah.johnson@email.com",
                "phone": "+1 555-0123",
                "experience_years": 3.0,
                "file_name": "Sarah_Johnson_CV.pdf",
                "final_score": 72.8,
                "matching_skills": ["python", "data science"],
                "missing_skills": ["tensorflow", "machine learning"],
                "recommendations": ["RECOMMENDED - Good potential"],
                "analysis_type": "enhanced_rag"
            },
            {
                "candidate_name": "Ahmed Hassan",
                "email": "ahmed.hassan@email.com",
                "phone": "+20 100 123 4567",
                "experience_years": 2.0,
                "file_name": "Ahmed_Hassan_CV.pdf",
                "final_score": 66.3,
                "matching_skills": ["python"],
                "missing_skills": ["machine learning", "tensorflow"],
                "recommendations": ["CONSIDER - Needs review"],
                "analysis_type": "enhanced_rag"
            }
        ],
        "total_candidates": 3,
        "analysis_timestamp": datetime.now().isoformat()
    }
}

# Save results file
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results_file = results_dir / f"ultimate_results_{timestamp}.json"

with open(results_file, 'w', encoding='utf-8') as f:
    json.dump(sample_results, f, indent=2, ensure_ascii=False)

print(f"Test results created: {results_file}")
print("Summary:")
print("  - 1 high priority candidate (85.2%): MED IHEB HICHRI")
print("  - 1 medium priority candidate (72.8%): Sarah Johnson")
print("  - 1 medium priority candidate (66.3%): Ahmed Hassan")