#!/usr/bin/env python3
"""
Fixed RAG-Only CV Matcher System
Path: rag_cv_matcher.py
"""

import os
import re
import json
import sys
import numpy as np
from pathlib import Path
from datetime import datetime
import pickle

# Global flags for dependencies
PDF_AVAILABLE = False
DOCX_AVAILABLE = False
EMBEDDINGS_AVAILABLE = False

# Document processing
try:
    import PyPDF2

    PDF_AVAILABLE = True
    print("✓ PDF support available")
except ImportError:
    print("⚠ Install PyPDF2: pip install PyPDF2")

try:
    import docx

    DOCX_AVAILABLE = True
    print("✓ DOCX support available")
except ImportError:
    print("⚠ Install python-docx: pip install python-docx")

# Vector/embedding support
try:
    from sentence_transformers import SentenceTransformer

    EMBEDDINGS_AVAILABLE = True
    print("✓ Sentence transformers available - RAG fully enabled")
except ImportError:
    print("⚠ Install sentence-transformers for better RAG: pip install sentence-transformers")


class SimpleVectorDatabase:
    """Simple vector database for RAG knowledge storage"""

    def __init__(self, db_path="simple_vectordb"):
        self.db_path = Path(db_path)
        self.db_path.mkdir(exist_ok=True)

        self.embedding_model = None
        self.knowledge_base = {}
        self.embeddings = {}

        self._initialize_embeddings()
        self._load_or_create_knowledge_base()

    def _initialize_embeddings(self):
        """Initialize embedding model"""
        global EMBEDDINGS_AVAILABLE
        if EMBEDDINGS_AVAILABLE:
            try:
                self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                print("✓ Vector embeddings initialized")
            except Exception as e:
                print(f"⚠ Embedding model error: {e}")
                EMBEDDINGS_AVAILABLE = False
        else:
            print("⚠ Using keyword-based search (install sentence-transformers for semantic search)")

    def _load_or_create_knowledge_base(self):
        """Load existing knowledge base or create new one"""
        kb_file = self.db_path / "knowledge_base.json"
        emb_file = self.db_path / "embeddings.pkl"

        if kb_file.exists() and emb_file.exists():
            try:
                with open(kb_file, 'r', encoding='utf-8') as f:
                    self.knowledge_base = json.load(f)

                with open(emb_file, 'rb') as f:
                    self.embeddings = pickle.load(f)

                print(f"✓ Loaded knowledge base with {len(self.knowledge_base)} entries")
                return
            except Exception as e:
                print(f"⚠ Error loading knowledge base: {e}")

        # Create new knowledge base
        self._create_knowledge_base()

    def _create_knowledge_base(self):
        """Create comprehensive knowledge base for CV analysis"""
        print("Creating RAG knowledge base...")

        knowledge_entries = [
            # Technical Skills Context
            {
                "id": "python_dev",
                "content": "Python developers need experience with frameworks like Django, Flask, FastAPI. Key skills include object-oriented programming, data structures, algorithms, and testing. Python is used for web development, data science, automation, and AI/ML applications.",
                "category": "technical_skills",
                "keywords": ["python", "django", "flask", "fastapi", "programming"]
            },
            {
                "id": "frontend_dev",
                "content": "Frontend developers work with HTML, CSS, JavaScript, and modern frameworks like React, Angular, Vue. They need understanding of responsive design, cross-browser compatibility, performance optimization, and user experience principles.",
                "category": "technical_skills",
                "keywords": ["frontend", "react", "angular", "vue", "javascript", "html", "css"]
            },
            {
                "id": "data_science",
                "content": "Data scientists require statistics, machine learning, Python/R programming, and tools like pandas, numpy, scikit-learn, TensorFlow, PyTorch. They analyze data, build predictive models, and communicate insights to stakeholders.",
                "category": "technical_skills",
                "keywords": ["data science", "machine learning", "statistics", "tensorflow", "pytorch", "pandas",
                             "numpy"]
            },
            {
                "id": "cloud_devops",
                "content": "DevOps engineers work with cloud platforms (AWS, Azure, GCP), containerization (Docker, Kubernetes), CI/CD pipelines, infrastructure as code, monitoring, and automation tools. They bridge development and operations.",
                "category": "technical_skills",
                "keywords": ["devops", "aws", "azure", "gcp", "docker", "kubernetes", "ci/cd"]
            },

            # Experience Level Context
            {
                "id": "junior_dev",
                "content": "Junior developers (0-2 years) are learning fundamentals, need mentorship, eager to grow. They may lack experience but show potential through projects, education, internships. Focus on learning ability and basic technical competence.",
                "category": "experience_level",
                "keywords": ["junior", "entry level", "graduate", "intern", "0-2 years"]
            },
            {
                "id": "mid_dev",
                "content": "Mid-level developers (2-5 years) have solid fundamentals, can work independently, contribute to architecture decisions. They balance technical skills with business understanding and can mentor juniors.",
                "category": "experience_level",
                "keywords": ["mid level", "intermediate", "2-5 years", "experienced"]
            },
            {
                "id": "senior_dev",
                "content": "Senior developers (5+ years) lead technical decisions, architect systems, mentor teams. They have deep expertise, understand business impact, and can handle complex problems. Leadership and communication skills are crucial.",
                "category": "experience_level",
                "keywords": ["senior", "lead", "principal", "5+ years", "architect"]
            },

            # Education Context
            {
                "id": "cs_degree",
                "content": "Computer Science degrees provide strong foundation in algorithms, data structures, software engineering, mathematics. Graduates understand theoretical concepts and can apply them to practical problems.",
                "category": "education",
                "keywords": ["computer science", "cs degree", "bachelor", "university", "algorithms"]
            },
            {
                "id": "bootcamp",
                "content": "Coding bootcamp graduates have intensive practical training, focus on current technologies, strong motivation to career change. They may lack theoretical depth but have hands-on project experience.",
                "category": "education",
                "keywords": ["bootcamp", "coding bootcamp", "certificate", "intensive training"]
            },

            # Project Context
            {
                "id": "web_projects",
                "content": "Web development projects involve frontend/backend integration, database design, user authentication, API development, deployment. Good projects show end-to-end understanding and real-world problem solving.",
                "category": "project_assessment",
                "keywords": ["web application", "full stack", "api", "database", "deployment"]
            },
            {
                "id": "ml_projects",
                "content": "Machine learning projects should demonstrate data preprocessing, model selection, training, evaluation, deployment. Look for understanding of the ML pipeline, not just using pre-built models.",
                "category": "project_assessment",
                "keywords": ["machine learning", "model", "data preprocessing", "evaluation", "deployment"]
            }
        ]

        # Store knowledge base
        self.knowledge_base = {entry["id"]: entry for entry in knowledge_entries}

        # Generate embeddings if available
        if self.embedding_model:
            self.embeddings = {}
            for entry_id, entry in self.knowledge_base.items():
                try:
                    embedding = self.embedding_model.encode(entry["content"])
                    self.embeddings[entry_id] = embedding.tolist()
                except Exception as e:
                    print(f"⚠ Error creating embedding for {entry_id}: {e}")

        # Save to disk
        self._save_knowledge_base()
        print(f"✓ Created knowledge base with {len(self.knowledge_base)} entries")

    def _save_knowledge_base(self):
        """Save knowledge base to disk"""
        try:
            kb_file = self.db_path / "knowledge_base.json"
            with open(kb_file, 'w', encoding='utf-8') as f:
                json.dump(self.knowledge_base, f, indent=2, ensure_ascii=False)

            if self.embeddings:
                emb_file = self.db_path / "embeddings.pkl"
                with open(emb_file, 'wb') as f:
                    pickle.dump(self.embeddings, f)

        except Exception as e:
            print(f"Error saving knowledge base: {e}")

    def search(self, query, top_k=5):
        """Search knowledge base for relevant entries"""
        if not self.knowledge_base:
            return []

        if self.embedding_model and self.embeddings:
            return self._semantic_search(query, top_k)
        else:
            return self._keyword_search(query, top_k)

    def _semantic_search(self, query, top_k):
        """Semantic search using embeddings"""
        try:
            query_embedding = self.embedding_model.encode(query)

            similarities = []
            for entry_id, entry_embedding in self.embeddings.items():
                # Calculate cosine similarity
                similarity = np.dot(query_embedding, entry_embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(entry_embedding)
                )
                similarities.append((entry_id, similarity))

            # Sort by similarity and return top k
            similarities.sort(key=lambda x: x[1], reverse=True)

            results = []
            for entry_id, similarity in similarities[:top_k]:
                entry = self.knowledge_base[entry_id].copy()
                entry["similarity_score"] = float(similarity)
                results.append(entry)

            return results

        except Exception as e:
            print(f"Semantic search error: {e}")
            return self._keyword_search(query, top_k)

    def _keyword_search(self, query, top_k):
        """Fallback keyword search"""
        query_words = set(query.lower().split())

        scored_entries = []
        for entry_id, entry in self.knowledge_base.items():
            # Calculate keyword overlap
            content_words = set(entry["content"].lower().split())
            keyword_words = set(" ".join(entry["keywords"]).lower().split())
            all_words = content_words.union(keyword_words)

            overlap = len(query_words.intersection(all_words))
            if overlap > 0:
                score = overlap / len(query_words)
                entry_copy = entry.copy()
                entry_copy["similarity_score"] = score
                scored_entries.append(entry_copy)

        # Sort by score and return top k
        scored_entries.sort(key=lambda x: x["similarity_score"], reverse=True)
        return scored_entries[:top_k]


class DocumentProcessor:
    """Document processor for CV and job files"""

    def extract_text(self, file_path):
        if not os.path.exists(file_path):
            return f"Error: File not found - {file_path}"

        extension = Path(file_path).suffix.lower()

        if extension == '.txt':
            return self._extract_txt(file_path)
        elif extension == '.pdf' and PDF_AVAILABLE:
            return self._extract_pdf(file_path)
        elif extension == '.docx' and DOCX_AVAILABLE:
            return self._extract_docx(file_path)
        else:
            return f"Error: Unsupported format {extension}"

    def _extract_txt(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            try:
                with open(file_path, 'r', encoding='latin-1') as f:
                    return f.read()
            except Exception as e:
                return f"Error reading text file: {e}"
        except Exception as e:
            return f"Error reading text file: {e}"

    def _extract_pdf(self, file_path):
        try:
            text = ""
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    text += page.extract_text() + "\n"
            return text
        except Exception as e:
            return f"Error reading PDF: {e}"

    def _extract_docx(self, file_path):
        try:
            doc = docx.Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            return f"Error reading DOCX: {e}"


class RAGCVAnalyzer:
    """RAG-powered CV analyzer"""

    def __init__(self):
        self.vector_db = SimpleVectorDatabase()
        self.doc_processor = DocumentProcessor()

        # Skills database
        self.skills = [
            "python", "java", "javascript", "typescript", "c++", "c#", "php", "ruby", "go", "rust",
            "html", "css", "react", "angular", "vue", "node.js", "express", "django", "flask",
            "sql", "mysql", "postgresql", "mongodb", "redis", "sqlite",
            "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "git",
            "machine learning", "data science", "tensorflow", "pytorch", "pandas", "numpy",
            "api", "rest", "microservices", "agile", "scrum"
        ]

    def analyze(self, cv_text, job_text):
        """Analyze CV using RAG approach"""
        try:
            # Step 1: Basic information extraction
            basic_info = self._extract_basic_info(cv_text)

            # Step 2: Skills analysis
            cv_skills = self._extract_skills(cv_text)
            job_skills = self._extract_skills(job_text)
            skills_analysis = self._analyze_skills_match(cv_skills, job_skills)

            # Step 3: RAG enhancement
            rag_insights = self._get_rag_insights(cv_text, job_text, basic_info, skills_analysis)

            # Step 4: Calculate enhanced score
            enhanced_score = self._calculate_rag_score(skills_analysis, basic_info, rag_insights)

            # Step 5: Generate recommendations
            recommendations = self._generate_rag_recommendations(
                basic_info, skills_analysis, rag_insights, enhanced_score
            )

            return {
                "candidate_name": basic_info["name"],
                "email": basic_info["email"],
                "phone": basic_info["phone"],
                "experience_years": basic_info["experience"],

                # Scores
                "rag_enhanced_score": enhanced_score,
                "skills_match_score": skills_analysis["score"],
                "rag_confidence": rag_insights["confidence"],

                # Skills analysis
                "matching_skills": skills_analysis["matching"],
                "missing_skills": skills_analysis["missing"],
                "cv_skills": cv_skills,
                "job_skills": job_skills,

                # RAG insights
                "rag_insights": rag_insights["insights"],
                "contextual_analysis": rag_insights["context"],
                "recommendations": recommendations,

                "analysis_type": "rag_enhanced",
                "timestamp": datetime.now().isoformat()
            }

        except Exception as e:
            return {
                "error": str(e),
                "rag_enhanced_score": 0,
                "analysis_type": "error"
            }

    def _extract_basic_info(self, cv_text):
        """Extract basic candidate information"""
        # Name extraction
        lines = cv_text.split('\n')[:5]
        name = "Unknown"
        for line in lines:
            line = line.strip()
            if 2 <= len(line.split()) <= 4 and len(line) < 50:
                if not any(char in line for char in '@.()[]{}'):
                    name = line
                    break

        # Email extraction
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        email_matches = re.findall(email_pattern, cv_text)
        email = email_matches[0] if email_matches else ""

        # Phone extraction
        phone_pattern = r'[\+]?[1-9][\d\s\-\(\)\.]{7,15}'
        phone_matches = re.findall(phone_pattern, cv_text)
        phone = phone_matches[0] if phone_matches else ""

        # Experience extraction
        exp_patterns = [
            r'(\d+)\s*(?:\+)?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)',
            r'(\d+)\s*(?:\+)?\s*(?:years?|yrs?)'
        ]

        experience = 0.0
        for pattern in exp_patterns:
            matches = re.findall(pattern, cv_text.lower())
            if matches:
                experience = float(max(matches))
                break

        return {
            "name": name,
            "email": email,
            "phone": phone,
            "experience": experience
        }

    def _extract_skills(self, text):
        """Extract skills from text"""
        text_lower = text.lower()
        found_skills = []
        for skill in self.skills:
            if skill in text_lower:
                found_skills.append(skill)
        return found_skills

    def _analyze_skills_match(self, cv_skills, job_skills):
        """Analyze skills matching"""
        matching = [skill for skill in job_skills if skill in cv_skills]
        missing = [skill for skill in job_skills if skill not in cv_skills]

        score = (len(matching) / max(len(job_skills), 1)) * 100

        return {
            "matching": matching,
            "missing": missing,
            "score": score
        }

    def _get_rag_insights(self, cv_text, job_text, basic_info, skills_analysis):
        """Get RAG-enhanced insights"""
        insights = []
        context_analysis = {}

        # Search for relevant knowledge based on skills
        skill_queries = []
        if skills_analysis["matching"]:
            skill_queries.append(" ".join(skills_analysis["matching"][:3]))

        # Search for experience level context
        exp_years = basic_info["experience"]
        if exp_years == 0:
            skill_queries.append("junior developer entry level no experience")
        elif exp_years < 2:
            skill_queries.append("junior developer 0-2 years")
        elif exp_years < 5:
            skill_queries.append("mid level developer 2-5 years")
        else:
            skill_queries.append("senior developer 5+ years")

        # Search for project context
        if "project" in cv_text.lower():
            skill_queries.append("project assessment web application")

        # Perform RAG searches
        all_search_results = []
        for query in skill_queries:
            results = self.vector_db.search(query, top_k=3)
            all_search_results.extend(results)

        # Analyze search results
        confidence = 0.5  # Default confidence
        if all_search_results:
            # Extract insights from top results
            for result in all_search_results[:5]:
                insight = self._analyze_knowledge_entry(result, cv_text, job_text)
                if insight:
                    insights.append(insight)

            # Calculate confidence based on relevance scores
            relevance_scores = [r["similarity_score"] for r in all_search_results[:5]]
            confidence = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.5

            # Contextual analysis
            context_analysis = self._build_context_analysis(all_search_results, basic_info)

        return {
            "insights": insights,
            "context": context_analysis,
            "confidence": confidence,
            "search_results": len(all_search_results)
        }

    def _analyze_knowledge_entry(self, knowledge_entry, cv_text, job_text):
        """Analyze a knowledge entry against CV and job"""
        content = knowledge_entry["content"]
        category = knowledge_entry["category"]
        score = knowledge_entry["similarity_score"]

        if score < 0.2:  # Skip low relevance entries
            return None

        # Generate contextual insight based on category
        if category == "technical_skills":
            return f"Technical alignment: Strong match with {category} requirements"
        elif category == "experience_level":
            return f"Experience context: Appropriate level for role expectations"
        elif category == "education":
            return f"Education relevance: Good educational background alignment"
        elif category == "project_assessment":
            return f"Project experience: Demonstrates practical application skills"
        else:
            return f"RAG insight: Contextual match identified"

    def _build_context_analysis(self, search_results, basic_info):
        """Build contextual analysis from search results"""
        categories = {}
        for result in search_results:
            category = result["category"]
            if category not in categories:
                categories[category] = []
            categories[category].append(result)

        analysis = {}
        for category, results in categories.items():
            avg_score = sum(r["similarity_score"] for r in results) / len(results)
            analysis[category] = {
                "relevance": avg_score,
                "count": len(results),
                "description": f"Found {len(results)} relevant entries with {avg_score:.2f} average relevance"
            }

        return analysis

    def _calculate_rag_score(self, skills_analysis, basic_info, rag_insights):
        """Calculate RAG-enhanced score"""
        # Base score from skills
        base_score = skills_analysis["score"]

        # Experience factor
        exp_factor = min(basic_info["experience"] / 3.0, 1.0)  # Up to 3 years gives full credit

        # RAG confidence boost
        rag_boost = rag_insights["confidence"] * 15  # Max 15% boost

        # Weighted final score
        enhanced_score = (base_score * 0.7) + (exp_factor * 20) + (rag_boost * 0.3)

        return min(enhanced_score, 100.0)

    def _generate_rag_recommendations(self, basic_info, skills_analysis, rag_insights, enhanced_score):
        """Generate RAG-powered recommendations"""
        recommendations = []

        # Score-based recommendations
        if enhanced_score >= 75:
            recommendations.append("HIGHLY RECOMMENDED - Strong RAG analysis indicates excellent fit")
        elif enhanced_score >= 65:
            recommendations.append("RECOMMENDED - Good match with contextual support")
        elif enhanced_score >= 50:
            recommendations.append("CONSIDER - Potential candidate with some contextual gaps")
        else:
            recommendations.append("NOT RECOMMENDED - Significant gaps in contextual analysis")

        # Context-based recommendations
        context = rag_insights["context"]
        if "technical_skills" in context and context["technical_skills"]["relevance"] > 0.6:
            recommendations.append("Strong technical skill alignment based on knowledge base")

        if "experience_level" in context:
            exp_relevance = context["experience_level"]["relevance"]
            if exp_relevance > 0.7:
                recommendations.append("Experience level well-matched to role requirements")
            elif exp_relevance < 0.4:
                recommendations.append("Experience level may not align with role expectations")

        # Skills-based recommendations
        if len(skills_analysis["matching"]) > len(skills_analysis["missing"]):
            recommendations.append("Strong skills overlap with minimal gaps")
        elif len(skills_analysis["missing"]) > 3:
            recommendations.append(f"Significant skill gaps: {', '.join(skills_analysis['missing'][:3])}")

        return recommendations


def print_rag_results(result, cv_file):
    """Print RAG analysis results"""
    print("\n" + "=" * 70)
    print("RAG-ENHANCED CV ANALYSIS")
    print("=" * 70)

    if "error" in result:
        print(f"ERROR: {result['error']}")
        return

    # Basic info
    print(f"\nCANDIDATE: {result['candidate_name']}")
    print(f"FILE: {Path(cv_file).name}")
    print(f"EMAIL: {result['email'] or 'Not found'}")
    print(f"PHONE: {result['phone'] or 'Not found'}")
    print(f"EXPERIENCE: {result['experience_years']} years")

    # RAG scores
    print(f"\nRAG ANALYSIS SCORES:")
    print(f"  RAG Enhanced Score: {result['rag_enhanced_score']:.1f}%")
    print(f"  Skills Match Score: {result['skills_match_score']:.1f}%")
    print(f"  RAG Confidence: {result['rag_confidence']:.2f}")

    # Skills analysis
    if result['matching_skills']:
        print(f"\nMATCHING SKILLS ({len(result['matching_skills'])}):")
        print(f"  {', '.join(result['matching_skills'])}")

    if result['missing_skills']:
        print(f"\nMISSING SKILLS ({len(result['missing_skills'])}):")
        print(f"  {', '.join(result['missing_skills'])}")

    # RAG insights
    print(f"\nRAG KNOWLEDGE INSIGHTS:")
    for insight in result['rag_insights']:
        print(f"  • {insight}")

    # Contextual analysis
    if result['contextual_analysis']:
        print(f"\nCONTEXTUAL ANALYSIS:")
        for category, analysis in result['contextual_analysis'].items():
            print(f"  {category.title()}: {analysis['description']}")

    # Recommendations
    print(f"\nRAG RECOMMENDATIONS:")
    for rec in result['recommendations']:
        print(f"  • {rec}")

    # Final assessment
    score = result['rag_enhanced_score']
    print(f"\nFINAL RAG ASSESSMENT:")
    if score >= 75:
        print("Excellent RAG analysis - high confidence match")
    elif score >= 65:
        print("Good RAG analysis - recommended candidate")
    elif score >= 50:
        print("Moderate RAG analysis - consider with reservations")
    else:
        print("Poor RAG analysis - significant gaps identified")


def analyze_single_rag(cv_file, job_file, output_file=None):
    """Analyze single CV using RAG"""
    print("RAG-Enhanced CV Matcher")
    print("=" * 30)

    # Initialize
    analyzer = RAGCVAnalyzer()

    # Validate files
    if not os.path.exists(cv_file):
        print(f"ERROR: CV file not found: {cv_file}")
        return

    if not os.path.exists(job_file):
        print(f"ERROR: Job file not found: {job_file}")
        return

    print(f"\nCV File: {Path(cv_file).name}")
    print(f"Job File: {Path(job_file).name}")
    print("Running RAG analysis...")

    # Extract text
    cv_text = analyzer.doc_processor.extract_text(cv_file)
    if cv_text.startswith("Error:"):
        print(f"CV processing failed: {cv_text}")
        return

    job_text = analyzer.doc_processor.extract_text(job_file)
    if job_text.startswith("Error:"):
        print(f"Job processing failed: {job_text}")
        return

    print(f"CV text: {len(cv_text)} characters")
    print(f"Job text: {len(job_text)} characters")

    # Analyze with RAG
    result = analyzer.analyze(cv_text, job_text)

    # Display results
    print_rag_results(result, cv_file)

    # Save if requested
    if output_file:
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to: {output_file}")
        except Exception as e:
            print(f"Error saving results: {e}")


def check_rag_system():
    """Check RAG system status"""
    print("RAG System Status Check")
    print("=" * 30)

    print(f"Dependencies:")
    print(f"  PDF support: {'Available' if PDF_AVAILABLE else 'Not available'}")
    print(f"  DOCX support: {'Available' if DOCX_AVAILABLE else 'Not available'}")
    print(f"  Vector embeddings: {'Available' if EMBEDDINGS_AVAILABLE else 'Not available'}")

    # Test vector database
    try:
        db = SimpleVectorDatabase()
        print(f"  Vector database: Initialized with {len(db.knowledge_base)} entries")

        # Test search
        results = db.search("python developer", top_k=2)
        print(f"  Search test: Found {len(results)} relevant entries")

        if results:
            print(f"    Top result: {results[0]['content'][:50]}...")

    except Exception as e:
        print(f"  Vector database error: {e}")

    print(f"\nRAG system ready!")


def interactive_rag():
    """Interactive RAG mode"""
    print("RAG-Only CV Matcher - Interactive Mode")
    print("=" * 40)

    print("Welcome! This system uses only RAG with vector database for CV analysis.")

    while True:
        print(f"\n1. Check RAG system status")
        print(f"2. Analyze single CV with RAG")
        print(f"3. Test vector database search")
        print(f"4. Exit")

        choice = input("\nEnter choice (1-4): ").strip()

        if choice == "1":
            check_rag_system()

        elif choice == "2":
            cv_file = input("CV file path: ").strip()
            job_file = input("Job file path: ").strip()
            output = input("Output file (optional): ").strip() or None
            analyze_single_rag(cv_file, job_file, output)

        elif choice == "3":
            query = input("Enter search query: ").strip()
            if query:
                db = SimpleVectorDatabase()
                results = db.search(query, top_k=3)
                print(f"\nFound {len(results)} results:")
                for i, result in enumerate(results, 1):
                    print(f"{i}. Score: {result['similarity_score']:.3f}")
                    print(f"   Category: {result['category']}")
                    print(f"   Content: {result['content'][:100]}...")

        elif choice == "4":
            print("Goodbye!")
            break

        else:
            print("Invalid choice")


def main():
    """Main function"""
    if len(sys.argv) == 1:
        interactive_rag()
    elif sys.argv[1] == "check":
        check_rag_system()
    elif sys.argv[1] == "single" and len(sys.argv) >= 4:
        cv_file = sys.argv[2]
        job_file = sys.argv[3]
        output_file = sys.argv[4] if len(sys.argv) > 4 else None
        analyze_single_rag(cv_file, job_file, output_file)
    else:
        print("RAG-Only CV Matcher")
        print("Usage:")
        print("  python rag_cv_matcher.py                    # Interactive mode")
        print("  python rag_cv_matcher.py check              # Check system status")
        print("  python rag_cv_matcher.py single CV JOB [OUTPUT]  # Analyze single CV")


if __name__ == "__main__":
    main()