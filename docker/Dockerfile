FROM python:3.11-slim

WORKDIR /app

# System dependencies for document parsing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libreoffice \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir ".[paddle,docling]"

# Copy application code
COPY src/ src/
COPY .env.example .env

# Create required directories
RUN mkdir -p /app/rag_storage /app/uploads /app/parser_output

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "inforag.main:app", "--host", "0.0.0.0", "--port", "8000"]
