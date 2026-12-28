# --- Stage 1: Build the React Frontend ---
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# --- Stage 2: Build the FastAPI Backend & Runtime ---
FROM python:3.12-slim

# Prevent python from writing pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Native runtime libraries for PDF extraction and ONNX inference.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libstdc++6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Set up a non-root user (good security practice and standard on PaaS)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Copy requirements and install dependencies
COPY --chown=user requirements-prod.txt .
RUN python -m pip install --no-cache-dir --user -r requirements-prod.txt && python -m pip check

# Copy built frontend static assets from Stage 1
COPY --from=frontend-builder --chown=user /app/frontend/dist ./frontend/dist

# Copy backend files
COPY --chown=user backend/ ./backend/

WORKDIR $HOME/app/backend

# Exercise the actual parser inside the final image, without keys or model downloads.
RUN python -c "import main" && python -m unittest discover -s tests -p test_pdf_parser.py -v

# Create uploads directory inside backend
RUN mkdir -p uploads

EXPOSE 7860

# Run FastAPI backend with port fallback to 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
