FROM python:3.11-slim

WORKDIR /app

# Install system tools needed for Playwright & audio/build basics if expanded later
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
