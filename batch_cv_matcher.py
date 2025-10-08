#!/usr/bin/env python3
"""
Batch CV Matcher - Process Multiple CVs Against Multiple Jobs
Analyzes all CVs against all job descriptions and provides ranked matches
"""

import os
import sys
import json
import asyncio
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple
from dataclasses import asdict

# Import your existing components
try:
    from rag_cv_matcher import RAGCVAnalyzer, DocumentProcessor

    RAG_AVAILABLE = True
except ImportError:
    print("❌ Could not import RAG components")
    RAG_AVAILABLE = False

# Try to import enhanced agent if available
try:
    sys.path.append(str(Path(__file__).parent / "src"))
    from src.agents.enhanced_rag_cv_agent import EnhancedRAGCVAgent

    ENHANCED_AGENT_AVAILABLE = True
except ImportError:
    ENHANCED_AGENT_AVAILABLE = False
    print("⚠ Enhanced agent not available - using RAG matcher only")

# Try pandas for Excel reports
try:
    import pandas as pd

    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("⚠ Pandas not available - Excel reports disabled")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BatchCVMatcher:
    """Batch process multiple CVs against multiple job descriptions"""

    def __init__(self, cvs_directory: str = "sample_data/cvs",
                 jobs_directory: str = "sample_data/jobs",
                 output_directory: str = "batch_results"):
        self.cvs_dir = Path(cvs_directory)
        self.jobs_dir = Path(jobs_directory)
        self.output_dir = Path(output_directory)

        # Create output directory
        self.output_dir.mkdir(exist_ok=True)

        # Initialize analyzers only if available
        self.rag_analyzer = None
        self.doc_processor = None
        self.enhanced_agent = None

        if RAG_AVAILABLE:
            try:
                self.rag_analyzer = RAGCVAnalyzer()
                self.doc_processor = DocumentProcessor()
                print("✅ RAG components initialized")
            except Exception as e:
                print(f"❌ RAG initialization error: {e}")
        else:
            print("❌ RAG components not available")

        # Results storage
        self.results = {}
        self.cv_data = {}
        self.job_data = {}

    async def initialize_enhanced_agent(self):
        """Initialize enhanced agent if available"""
        if ENHANCED_AGENT_AVAILABLE:
            try:
                self.enhanced_agent = EnhancedRAGCVAgent()
                success = await self.enhanced_agent.initialize()
                if success:
                    logger.info("Enhanced RAG agent initialized successfully")
                    return True
                else:
                    logger.warning("Enhanced agent initialization failed")
            except Exception as e:
                logger.error(f"Enhanced agent error: {e}")
        return False

    def discover_files(self):
        """Discover all CV and job files"""
        print(f"\n=== Discovering Files ===")

        # Find CV files
        cv_extensions = ['.pdf', '.docx', '.txt', '.png', '.jpg', '.jpeg']
        cv_files = []
        for ext in cv_extensions:
            cv_files.extend(list(self.cvs_dir.glob(f"*{ext}")))
            cv_files.extend(list(self.cvs_dir.glob(f"**/*{ext}")))  # Recursive

        # Find job files
        job_extensions = ['.pdf', '.docx', '.txt']
        job_files = []
        for ext in job_extensions:
            job_files.extend(list(self.jobs_dir.glob(f"*{ext}")))
            job_files.extend(list(self.jobs_dir.glob(f"**/*{ext}")))  # Recursive

        # Remove duplicates
        cv_files = list(set(cv_files))
        job_files = list(set(job_files))

        print(f"Found {len(cv_files)} CV files:")
        for cv in cv_files:
            print(f"  📄 {cv.name}")

        print(f"\nFound {len(job_files)} job description files:")
        for job in job_files:
            print(f"  💼 {job.name}")

        return cv_files, job_files

    def extract_cv_data(self, cv_files: List[Path]) -> Dict[str, Dict]:
        """Extract data from all CV files"""
        print(f"\n=== Processing CV Files ===")
        cv_data = {}

        for i, cv_file in enumerate(cv_files, 1):
            print(f"Processing CV {i}/{len(cv_files)}: {cv_file.name}")

            try:
                # Extract text (handle different return formats)
                extraction_result = self.doc_processor.extract_text(str(cv_file))

                if isinstance(extraction_result, tuple) and len(extraction_result) == 3:
                    cv_text, confidence, method = extraction_result
                elif isinstance(extraction_result, tuple) and len(extraction_result) == 2:
                    cv_text, confidence = extraction_result
                    method = "unknown"
                else:
                    cv_text = extraction_result
                    confidence = 1.0
                    method = "direct"

                if isinstance(cv_text, str) and cv_text.startswith("Error:"):
                    print(f"  ❌ Failed: {cv_text}")
                    continue

                # Analyze with RAG
                rag_result = self.rag_analyzer.analyze(cv_text, "")  # Empty job for basic analysis

                cv_data[str(cv_file)] = {
                    "file_name": cv_file.name,
                    "file_path": str(cv_file),
                    "text": cv_text,
                    "text_length": len(cv_text),
                    "extraction_method": method,
                    "extraction_confidence": confidence,
                    "candidate_name": rag_result.get("candidate_name", "Unknown"),
                    "email": rag_result.get("email", ""),
                    "phone": rag_result.get("phone", ""),
                    "experience_years": rag_result.get("experience_years", 0),
                    "cv_skills": rag_result.get("cv_skills", []),
                    "basic_analysis": rag_result
                }

                print(f"  ✅ Success: {result['candidate_name']} ({len(cv_text)} chars)")

            except Exception as e:
                print(f"  ❌ Error processing {cv_file.name}: {e}")

        print(f"\nSuccessfully processed {len(cv_data)} CVs")
        return cv_data

    def extract_job_data(self, job_files: List[Path]) -> Dict[str, Dict]:
        """Extract data from all job files"""
        print(f"\n=== Processing Job Files ===")
        job_data = {}

        for i, job_file in enumerate(job_files, 1):
            print(f"Processing Job {i}/{len(job_files)}: {job_file.name}")

            try:
                # Extract text (handle different return formats)
                extraction_result = self.doc_processor.extract_text(str(job_file))

                if isinstance(extraction_result, tuple) and len(extraction_result) == 3:
                    job_text, confidence, method = extraction_result
                elif isinstance(extraction_result, tuple) and len(extraction_result) == 2:
                    job_text, confidence = extraction_result
                    method = "unknown"
                else:
                    job_text = extraction_result
                    confidence = 1.0
                    method = "direct"

                if isinstance(job_text, str) and job_text.startswith("Error:"):
                    print(f"  ❌ Failed: {job_text}")
                    continue

                # Extract job title and required skills (basic)
                job_title = self._extract_job_title(job_text)
                required_skills = self._extract_job_skills(job_text)

                job_data[str(job_file)] = {
                    "file_name": job_file.name,
                    "file_path": str(job_file),
                    "text": job_text,
                    "text_length": len(job_text),
                    "extraction_method": method,
                    "extraction_confidence": confidence,
                    "job_title": job_title,
                    "required_skills": required_skills,
                    "description_preview": job_text[:200] + "..." if len(job_text) > 200 else job_text
                }

                print(f"  ✅ Success: {job_title} ({len(required_skills)} skills)")

            except Exception as e:
                print(f"  ❌ Error processing {job_file.name}: {e}")

        print(f"\nSuccessfully processed {len(job_data)} job descriptions")
        return job_data

    def _extract_job_title(self, job_text: str) -> str:
        """Extract job title from job description"""
        lines = job_text.split('\n')[:10]

        job_keywords = ['developer', 'engineer', 'manager', 'analyst', 'specialist', 'coordinator', 'scientist']

        for line in lines:
            line = line.strip()
            if any(keyword in line.lower() for keyword in job_keywords):
                return line

        # Fallback to first non-empty line
        for line in lines:
            if line.strip():
                return line.strip()

        return "Unknown Position"

    def _extract_job_skills(self, job_text: str) -> List[str]:
        """Extract required skills from job description"""
        skills_db = [
            "python", "java", "javascript", "typescript", "react", "angular", "vue",
            "docker", "kubernetes", "aws", "azure", "gcp", "sql", "mongodb",
            "machine learning", "data science", "api", "rest", "django", "flask",
            "node.js", "express", "git", "ci/cd", "devops", "html", "css"
        ]

        job_lower = job_text.lower()
        found_skills = [skill for skill in skills_db if skill in job_lower]
        return found_skills

    async def analyze_matches(self, cv_data: Dict, job_data: Dict) -> Dict[str, List]:
        """Analyze all CV-Job combinations"""
        print(f"\n=== Analyzing CV-Job Matches ===")
        print(
            f"Total combinations to analyze: {len(cv_data)} CVs × {len(job_data)} jobs = {len(cv_data) * len(job_data)}")

        # Results will be organized by job
        job_results = {}

        job_count = 0
        for job_path, job_info in job_data.items():
            job_count += 1
            job_title = job_info["job_title"]
            print(f"\nAnalyzing job {job_count}/{len(job_data)}: {job_title}")

            # Analyze each CV against this job
            cv_matches = []

            for cv_count, (cv_path, cv_info) in enumerate(cv_data.items(), 1):
                candidate_name = cv_info["candidate_name"]
                print(f"  CV {cv_count}/{len(cv_data)}: {candidate_name}")

                try:
                    # Use enhanced agent if available, otherwise RAG analyzer
                    if self.enhanced_agent:
                        # Enhanced analysis with web scraping
                        result = await self.enhanced_agent.analyze_cv(
                            cv_info["text"],
                            job_info["text"]
                        )

                        match_data = {
                            "cv_path": cv_path,
                            "candidate_name": candidate_name,
                            "email": cv_info["email"],
                            "phone": cv_info["phone"],
                            "experience_years": cv_info["experience_years"],
                            "file_name": cv_info["file_name"],

                            # Enhanced scores
                            "final_score": result.final_score,
                            "basic_score": result.basic_score,
                            "rag_enhanced_score": result.rag_enhanced_score,
                            "confidence": result.confidence,

                            # Skills analysis
                            "skills_analysis": result.skills_analysis,
                            "experience_analysis": result.experience_analysis,

                            # Web data
                            "web_data": result.web_data,
                            "urls_found": result.web_data.get("urls_found", []),
                            "web_score_boost": result.web_data.get("web_score_boost", 0),

                            # AI insights
                            "llm_insights": result.llm_insights,
                            "recommendations": result.recommendations,

                            "analysis_type": "enhanced_rag",
                            "processing_time": result.processing_time
                        }
                    else:
                        # Standard RAG analysis
                        result = self.rag_analyzer.analyze(cv_info["text"], job_info["text"])

                        match_data = {
                            "cv_path": cv_path,
                            "candidate_name": candidate_name,
                            "email": cv_info["email"],
                            "phone": cv_info["phone"],
                            "experience_years": cv_info["experience_years"],
                            "file_name": cv_info["file_name"],

                            # RAG scores
                            "final_score": result.get("rag_enhanced_score", 0),
                            "rag_enhanced_score": result.get("rag_enhanced_score", 0),
                            "skills_match_score": result.get("skills_match_score", 0),
                            "rag_confidence": result.get("rag_confidence", 0),

                            # Skills
                            "matching_skills": result.get("matching_skills", []),
                            "missing_skills": result.get("missing_skills", []),
                            "cv_skills": result.get("cv_skills", []),
                            "job_skills": result.get("job_skills", []),

                            # RAG insights
                            "rag_insights": result.get("rag_insights", []),
                            "recommendations": result.get("recommendations", []),

                            "analysis_type": "rag_only",
                            "timestamp": result.get("timestamp", "")
                        }

                    cv_matches.append(match_data)
                    print(f"    Score: {match_data['final_score']:.1f}%")

                except Exception as e:
                    logger.error(f"Error analyzing {candidate_name} for {job_title}: {e}")
                    continue

            # Sort matches by score (descending)
            cv_matches.sort(key=lambda x: x["final_score"], reverse=True)

            job_results[job_path] = {
                "job_info": job_info,
                "matches": cv_matches,
                "total_candidates": len(cv_matches),
                "analysis_timestamp": datetime.now().isoformat()
            }

            # Show top 3 matches for this job
            print(f"  Top 3 matches for {job_title}:")
            for i, match in enumerate(cv_matches[:3], 1):
                print(f"    {i}. {match['candidate_name']} - {match['final_score']:.1f}%")

        return job_results

    def generate_reports(self, results: Dict) -> None:
        """Generate comprehensive reports"""
        print(f"\n=== Generating Reports ===")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 1. Save detailed JSON results
        detailed_file = self.output_dir / f"detailed_results_{timestamp}.json"
        with open(detailed_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        print(f"✅ Detailed results: {detailed_file}")

        # 2. Generate summary report
        summary_file = self.output_dir / f"summary_report_{timestamp}.txt"
        self._generate_summary_report(results, summary_file)
        print(f"✅ Summary report: {summary_file}")

        # 3. Generate Excel report
        try:
            excel_file = self.output_dir / f"cv_matches_{timestamp}.xlsx"
            self._generate_excel_report(results, excel_file)
            print(f"✅ Excel report: {excel_file}")
        except Exception as e:
            print(f"⚠ Excel report failed: {e}")

        # 4. Generate ranking report
        ranking_file = self.output_dir / f"job_rankings_{timestamp}.txt"
        self._generate_ranking_report(results, ranking_file)
        print(f"✅ Ranking report: {ranking_file}")

    def _generate_summary_report(self, results: Dict, output_file: Path):
        """Generate text summary report"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("CV MATCHING BATCH ANALYSIS SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Jobs Analyzed: {len(results)}\n\n")

            for job_path, job_data in results.items():
                job_info = job_data["job_info"]
                matches = job_data["matches"]

                f.write(f"\nJOB: {job_info['job_title']}\n")
                f.write("-" * 50 + "\n")
                f.write(f"File: {job_info['file_name']}\n")
                f.write(f"Required Skills: {', '.join(job_info['required_skills'])}\n")
                f.write(f"Total Candidates Analyzed: {len(matches)}\n")

                if matches:
                    f.write(f"\nTOP 5 CANDIDATES:\n")
                    for i, match in enumerate(matches[:5], 1):
                        f.write(f"{i}. {match['candidate_name']} - {match['final_score']:.1f}%\n")
                        f.write(f"   Email: {match['email']}\n")
                        f.write(f"   Experience: {match['experience_years']} years\n")

                        # Show matching skills if available
                        if 'matching_skills' in match and match['matching_skills']:
                            skills_str = ', '.join(match['matching_skills'][:5])
                            f.write(f"   Key Skills: {skills_str}\n")

                        f.write(f"\n")

                    # Statistics
                    scores = [m["final_score"] for m in matches]
                    f.write(f"STATISTICS:\n")
                    f.write(f"  Highest Score: {max(scores):.1f}%\n")
                    f.write(f"  Average Score: {sum(scores) / len(scores):.1f}%\n")
                    f.write(f"  Candidates Above 70%: {sum(1 for s in scores if s >= 70)}\n")
                    f.write(f"  Candidates Above 50%: {sum(1 for s in scores if s >= 50)}\n")

                f.write(f"\n")

    def _generate_excel_report(self, results: Dict, output_file: Path):
        """Generate Excel report with multiple sheets"""
        if not PANDAS_AVAILABLE:
            print("⚠ Pandas not available - skipping Excel report")
            return

        try:
            with pd.ExcelWriter(output_file, engine='openpyxl') as writer:

                # Overview sheet
                overview_data = []
                for job_path, job_data in results.items():
                    job_info = job_data["job_info"]
                    matches = job_data["matches"]

                    if matches:
                        scores = [m["final_score"] for m in matches]
                        top_candidate = matches[0]

                        overview_data.append({
                            "Job Title": job_info["job_title"],
                            "Job File": job_info["file_name"],
                            "Required Skills": ', '.join(job_info["required_skills"]),
                            "Total Candidates": len(matches),
                            "Top Candidate": top_candidate["candidate_name"],
                            "Top Score": f"{top_candidate['final_score']:.1f}%",
                            "Average Score": f"{sum(scores) / len(scores):.1f}%",
                            "Candidates >70%": sum(1 for s in scores if s >= 70),
                            "Candidates >50%": sum(1 for s in scores if s >= 50)
                        })

                overview_df = pd.DataFrame(overview_data)
                overview_df.to_excel(writer, sheet_name='Overview', index=False)

                # Detailed matches for each job
                for job_path, job_data in results.items():
                    job_info = job_data["job_info"]
                    matches = job_data["matches"]

                    if matches:
                        job_sheet_data = []
                        for match in matches:
                            row = {
                                "Rank": matches.index(match) + 1,
                                "Candidate Name": match["candidate_name"],
                                "Email": match["email"],
                                "Phone": match["phone"],
                                "Experience (Years)": match["experience_years"],
                                "Final Score": f"{match['final_score']:.1f}%",
                                "File Name": match["file_name"]
                            }

                            # Add skills if available
                            if 'matching_skills' in match:
                                row["Matching Skills"] = ', '.join(match['matching_skills'])
                            if 'missing_skills' in match:
                                row["Missing Skills"] = ', '.join(match['missing_skills'])

                            # Add web data if available
                            if 'urls_found' in match:
                                row["URLs Found"] = len(match['urls_found'])
                            if 'web_score_boost' in match:
                                row["Web Boost"] = f"{match['web_score_boost']:.1f}%"

                            job_sheet_data.append(row)

                        job_df = pd.DataFrame(job_sheet_data)

                        # Clean sheet name
                        sheet_name = job_info["job_title"][:30].replace('/', '_').replace('\\', '_')
                        job_df.to_excel(writer, sheet_name=sheet_name, index=False)
        except Exception as e:
            print(f"Excel report generation failed: {e}")

    def _generate_ranking_report(self, results: Dict, output_file: Path):
        """Generate ranking-focused report"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("JOB-SPECIFIC CANDIDATE RANKINGS\n")
            f.write("=" * 60 + "\n\n")

            for job_path, job_data in results.items():
                job_info = job_data["job_info"]
                matches = job_data["matches"]

                f.write(f"\n🎯 {job_info['job_title']}\n")
                f.write("=" * len(job_info['job_title']) + "===\n")
                f.write(f"Required Skills: {', '.join(job_info['required_skills'])}\n\n")

                if matches:
                    f.write("CANDIDATE RANKING:\n")
                    f.write("-" * 40 + "\n")

                    for i, match in enumerate(matches, 1):
                        f.write(f"{i:2d}. {match['candidate_name']:<25} {match['final_score']:5.1f}%")

                        # Add recommendation indicator
                        score = match['final_score']
                        if score >= 80:
                            f.write(" 🟢 HIGHLY RECOMMENDED")
                        elif score >= 65:
                            f.write(" 🟡 RECOMMENDED")
                        elif score >= 50:
                            f.write(" 🟠 CONSIDER")
                        else:
                            f.write(" 🔴 LOW MATCH")

                        f.write(f"\n")

                        # Show key info for top candidates
                        if i <= 5:
                            f.write(f"     📧 {match['email']}\n")
                            if match['experience_years'] > 0:
                                f.write(f"     💼 {match['experience_years']} years experience\n")

                            # Show web presence if available
                            if 'urls_found' in match and match['urls_found']:
                                f.write(f"     🌐 {len(match['urls_found'])} online profiles\n")

                        f.write(f"\n")
                else:
                    f.write("No candidates analyzed for this position.\n")

                f.write(f"\n")

    def display_console_summary(self, results: Dict):
        """Display summary in console"""
        print(f"\n" + "=" * 80)
        print("BATCH ANALYSIS COMPLETE")
        print("=" * 80)

        for job_path, job_data in results.items():
            job_info = job_data["job_info"]
            matches = job_data["matches"]

            print(f"\n🎯 {job_info['job_title']}")
            print(f"   Required Skills: {', '.join(job_info['required_skills'][:5])}")
            print(f"   Candidates Analyzed: {len(matches)}")

            if matches:
                print(f"   Top 3 Matches:")
                for i, match in enumerate(matches[:3], 1):
                    score = match['final_score']
                    status = "🟢" if score >= 70 else "🟡" if score >= 50 else "🔴"
                    print(f"      {i}. {status} {match['candidate_name']} - {score:.1f}%")

        print(f"\n📊 Analysis Summary:")
        total_jobs = len(results)
        total_combinations = sum(len(job_data["matches"]) for job_data in results.values())
        print(f"   Jobs Analyzed: {total_jobs}")
        print(f"   Total CV-Job Combinations: {total_combinations}")
        print(f"   Results saved to: {self.output_dir}")

    async def run_batch_analysis(self):
        """Run complete batch analysis"""
        print("CV BATCH MATCHER")
        print("=" * 50)
        print(f"CVs Directory: {self.cvs_dir}")
        print(f"Jobs Directory: {self.jobs_dir}")
        print(f"Output Directory: {self.output_dir}")

        # Check if components are available
        if not self.rag_analyzer or not self.doc_processor:
            print("❌ RAG components not initialized properly!")
            print("Make sure rag_cv_matcher.py is in the same directory")
            return

        # Initialize enhanced agent if available
        enhanced_available = await self.initialize_enhanced_agent()

        # Discover files
        cv_files, job_files = self.discover_files()

        if not cv_files:
            print("❌ No CV files found! Add PDF, DOCX, or TXT files to the CVs directory.")
            return

        if not job_files:
            print("❌ No job description files found! Add files to the jobs directory.")
            return

        # Extract data
        self.cv_data = self.extract_cv_data(cv_files)
        self.job_data = self.extract_job_data(job_files)

        if not self.cv_data:
            print("❌ No CVs could be processed!")
            print("Check the error messages above for details.")
            return

        if not self.job_data:
            print("❌ No job descriptions could be processed!")
            print("Check the error messages above for details.")
            return

        # Analyze matches
        results = await self.analyze_matches(self.cv_data, self.job_data)

        # Generate reports
        self.generate_reports(results)

        # Display summary
        self.display_console_summary(results)

        return results


async def main():
    """Main function"""
    matcher = BatchCVMatcher()
    await matcher.run_batch_analysis()


if __name__ == "__main__":
    asyncio.run(main())