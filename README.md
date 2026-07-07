# AI Resume Screener Backend

FastAPI backend for explainable resume ranking.

## What Changed

The backend now uses:
- canonical skill normalization
- domain classification
- skill expansion for stacks and business concepts
- semantic skill matching with sentence-transformers
- weighted scoring with penalties
- explanation generation for each candidate

## API

- `GET /` returns `{ "status": "running" }`
- `GET /health` returns `{ "status": "healthy" }`
- `POST /api/rank-resumes` accepts `job_description` and resume uploads

## Local Development

1. Create a virtual environment.
2. Activate it.
3. Install dependencies with `pip install -r requirements.txt`.
4. Copy `.env.example` to `.env` if you want to override defaults.
5. Start the API with:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 7860 --reload
```

## Docker

Build the image:

```bash
docker build -t ai-resume-ranking-backend .
```

Run the container:

```bash
docker run --rm -p 7860:7860 --env-file .env ai-resume-ranking-backend
```

## Hugging Face Spaces

This backend is compatible with Hugging Face Docker Spaces.

1. Create a new Space and choose the Docker SDK.
2. Push this backend repository contents to the Space.
3. Ensure the Space uses the `Dockerfile` in the backend root.
4. The container starts with `uvicorn app.main:app --host 0.0.0.0 --port 7860`.
5. Verify `/` and `/health` after deployment.

## Endpoint Details

`POST /api/rank-resumes`

Request form fields:
- `job_description`
- `resumes`

Response fields include:
- `domain_detected`
- `domain_confidence`
- `semantic_similarity`
- `skill_match_score`
- `related_skill_score`
- `experience_match_score`
- `final_score`
- `matched_skills`
- `related_skills_detected`
- `missing_skills`
- `missing_certifications`
- `explanation`

## Validation

Run the backend tests with:

```bash
python -m unittest discover -s tests
```

For a containerized check, build and run the Docker image, then open `/docs` and `/health`.

## Structure

```
backend/
├── app/
│   ├── api/
│   ├── data/
│   ├── services/
│   └── utils/
└── tests/
```