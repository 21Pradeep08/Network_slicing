FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Create output directories
RUN mkdir -p outputs/models outputs/plots outputs/logs outputs/results

# Expose API port
EXPOSE 8000

# Default: start API server
CMD ["python", "main.py", "serve"]
