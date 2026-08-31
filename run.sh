#!/bin/bash
# Start both backend and frontend
echo "Starting RAG Chatbot..."
cd "$(dirname "$0")"

# Create data directories
mkdir -p data/chroma_db

# Start FastAPI backend in background
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!
echo "Backend started (PID: $BACKEND_PID)"

# Wait for backend to be ready
sleep 3

# Start Streamlit frontend
streamlit run frontend/app.py --server.port 8501
