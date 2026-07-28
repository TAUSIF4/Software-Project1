# Student Performance Prediction System

A full-stack machine learning project that predicts a student's exam score from academic and lifestyle inputs.

## Tech Stack

- Flask for the backend and REST APIs
- NumPy-based linear regression for the ML model
- SQLite for storing prediction history
- HTML, CSS, and JavaScript for the frontend

## Features

- Predict student exam performance using ML
- Retrain the model from the UI
- Store and view recent predictions
- Clean responsive dashboard

## Project Structure

```text
.
├── app.py
├── backend
│   ├── database.py
│   └── model_utils.py
├── data
├── frontend
│   ├── static
│   │   ├── app.js
│   │   └── style.css
│   └── templates
│       └── index.html
├── models
├── README.md
└── requirements.txt
```

## Run Locally

1. Create a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the app:

   ```bash
   python app.py
   ```

4. Open the app in your browser:

   ```text
   http://127.0.0.1:5000
   ```

## API Endpoints

- `GET /api/history` returns recent saved predictions
- `POST /api/predict` predicts a new score and saves the record
- `POST /api/retrain` retrains the model and updates metrics

## Sample Input

```json
{
  "student_name": "Riya",
  "hours_studied": 6.5,
  "attendance": 92,
  "previous_score": 78,
  "assignments_completed": 8,
  "sleep_hours": 7.5,
  "sample_question_papers_practiced": 6,
  "extracurricular_activities": 1
}
```
# Project-Review-1
