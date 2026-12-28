# Resume ATS Analyzer

A Streamlit app that reviews a PDF, DOCX, or TXT resume with Gemini and returns an estimated ATS-readiness score, strengths, critical issues, keyword gaps, formatting feedback, and prioritized suggestions. Add a target job description for role-aware feedback.

## Run locally

1. Use Python 3.11 or newer.
2. Install dependencies with `pip install -r requirements.txt`.
3. Set `GEMINI_API_KEY` in the environment or in `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-key"
```

4. Start the app with `streamlit run app.py`.

## Privacy and limits

- Accepted formats are PDF, DOCX, and TXT. Maximum file size is 20 MB.
- Resume contents are sent to the configured Gemini API. The app attempts to delete the provider-side upload after each request, including if generation fails.
- Uploaded files and results are not saved in a database. Streamlit session state holds the visible result for the current session.
- The score is an AI estimate, not an official score from an employer ATS.
- Verify all suggestions and only add claims or keywords that are accurate for the candidate.
