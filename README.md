# Resume ATS Analyzer

A responsive resume review web app built with FastAPI and Gemini. The ASGI app is exported as `app` from the root `app.py`, which matches Vercel's Python runtime entrypoint convention.

## Deploy on Vercel

1. Import this repository and use the repository root as the Root Directory.
2. Deploy the branch containing this FastAPI conversion, or merge the reviewed PR into the deployment branch.
3. Add `GEMINI_API_KEY` to the Vercel project's Environment Variables for Preview and Production, then redeploy.
4. Vercel detects FastAPI from `requirements.txt`; no custom build command or output directory is needed.

The provided deployment screenshot shows Vercel building `main` at commit `949690e`, before this conversion. That older Streamlit source will continue to fail with `PYTHON_ENTRYPOINT_NOT_FOUND`; Vercel must build the updated branch or a merge containing these changes.

## Run locally

Use Python 3.12 or newer, run `pip install -r requirements.txt`, set `GEMINI_API_KEY`, then run `uvicorn app:app --reload`. Open `http://127.0.0.1:8000`.

## Privacy and limits

- `GET /` serves the web interface, `GET /health` is a health check, and `POST /api/analyze` accepts multipart fields `resume` and `job_description`.
- Resume formats: PDF, DOCX, TXT. Maximum size: 20 MB.
- Resume contents are sent to the configured Gemini API. The app attempts to delete its provider-side upload after processing and does not store files or results in a database.
- The score is an AI estimate, not an official score from an employer ATS. Verify recommendations and only add accurate claims.
- Configure `GEMINI_API_KEY` in Vercel. Do not commit it to Git.
