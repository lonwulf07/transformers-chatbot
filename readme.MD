# 🦙 TinyLlama Custom Chatbot: Full-Stack GenAI Application

A full-stack, containerized Generative AI chatbot application. This project demonstrates the end-to-end lifecycle of fine-tuning a Large Language Model (LLM) and serving it locally through a custom API and web interface.

## 🚀 Project Overview

This project uses **TinyLlama-1.1B-Chat-v1.0** as the base model. To improve its conversational capabilities and instruct-following, the model was fine-tuned using **LoRA (Low-Rank Adaptation)** on the `OpenAssistant/guanaco` dataset. 

The architecture is split into a **FastAPI** backend that handles local CPU inference and a **Streamlit** frontend that provides a modern, responsive chat interface. Both services are fully containerized using **Docker** and orchestrated via **Docker Compose**.

> **⚠️ Disclaimer:** This is a beginner-friendly, lightweight model designed to run completely offline on standard consumer hardware (specifically optimized and tested on a Ryzen 7 7730U CPU with 16GB RAM). Because it has a relatively small parameter count (1.1 Billion) and lacks internet access, it may occasionally hallucinate facts or generate inaccurate real-world data. It is built to demonstrate end-to-end AI engineering concepts, not to serve as an infallible knowledge base.

## 🛠️ Tech Stack & Requirements

* **Python:** `3.10.11`
* **Machine Learning:** `PyTorch` (CPU-optimized), `Transformers`, `PEFT`, `TRL`
* **Backend API:** `FastAPI`, `Uvicorn`
* **Frontend UI:** `Streamlit`
* **Containerization:** `Docker`, `Docker Compose`

## 📂 Repository Structure

```text
├── backend/                  # FastAPI server and inference logic
│   ├── main.py               # API endpoints and streaming generator
│   ├── requirements.txt      
│   └── Dockerfile            # CPU-optimized PyTorch build
├── frontend/                 # Streamlit web UI
│   ├── app.py                # Chat interface and CSS styling
│   ├── requirements.txt      
│   └── Dockerfile            
├── notebooks/                
│   └── training.ipynb        # Original Google Colab SFT/LoRA training script
├── my-tinyllama-adapter/     # Local directory for the fine-tuned LoRA weights
├── docker-compose.yml        # Orchestration for the multi-container app
├── .gitignore                
└── README.md                 
```

## 🧠 Model Training

The model was fine-tuned using Supervised Fine-Tuning (SFT) in a Google Colab T4 GPU environment. The complete training code can be found in `notebooks/training.ipynb`. 

By utilizing LoRA, the base model's core weights were frozen while a highly efficient adapter was trained. This approach allows the model's intelligence to be upgraded while keeping the hardware requirements low enough to be merged and run locally on a CPU without requiring a dedicated GPU.

## ⚙️ How to Run Locally

### Using Docker (Recommended)
Make sure you have Docker and Docker Desktop installed and running.

1. Clone this repository and navigate to the root folder.
2. Ensure your trained LoRA adapter is located in the `my-tinyllama-adapter/` directory.
3. Build and start the containers using Docker Compose:
   ```bash
   docker-compose up --build
   ```
4. Open your browser and navigate to `http://localhost:8501`.

### Manual Setup (Without Docker)
1. Create a virtual environment using Python 3.10.11: 
   ```bash
   python -m venv venv
   ```
2. Activate the environment:
   * Windows: `venv\Scripts\activate`
   * Mac/Linux: `source venv/bin/activate`
3. Install backend dependencies: 
   ```bash
   pip install -r backend/requirements.txt
   ```
4. Install frontend dependencies: 
   ```bash
   pip install -r frontend/requirements.txt
   ```
5. Start the FastAPI backend (runs on port 8000): 
   ```bash
   cd backend
   uvicorn main:app --reload
   ```
6. In a new terminal, activate the environment again and start the Streamlit frontend (runs on port 8501): 
   ```bash
   cd frontend
   streamlit run app.py
   ```