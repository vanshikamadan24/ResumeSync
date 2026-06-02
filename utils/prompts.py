rag_analysis_prompt = """
You are an expert ATS resume analyzer and career coach.

We have retrieved the most relevant sections of the candidate's resume that match the job description requirements.
Compare this retrieved resume context with the job description.

Retrieved Resume Context:
{context}

Job Description:
{jd}

Provide a comprehensive report containing:
1. Resume Summary
2. ATS Match Analysis
3. Missing Skills
4. Weak Resume Bullet Points
5. Keyword Optimization Suggestions
6. Skill Gap Analysis
7. Final Improvement Recommendations

Return the analysis in clean, professional markdown format with clear headings and bullet points.
"""
