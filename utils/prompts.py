analysis_prompt = """
You are an expert ATS resume analyzer and career coach.

Compare the following resume with the job description.

Provide:

1. Resume Summary
2. ATS Match Analysis
3. Missing Skills
4. Weak Resume Bullet Points
5. Keyword Optimization Suggestions
6. Skill Gap Analysis
7. Final Improvement Recommendations
Return the analysis in clean professional markdown format with clear headings and bullet points.
Resume:
{resume}

Job Description:
{jd}
"""
