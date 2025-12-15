#!/usr/bin/env bash
# Script to run the FastAPI server locally

uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

