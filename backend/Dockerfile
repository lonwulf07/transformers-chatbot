# Use a lightweight Python base
FROM python:3.10-slim

WORKDIR /app

# Install requirements first to cache the layer
COPY requirements.txt .

# Install CPU-only PyTorch to save massive amounts of space
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Copy the backend code
COPY . .

# Expose the FastAPI port
EXPOSE 8000

# Start the server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]