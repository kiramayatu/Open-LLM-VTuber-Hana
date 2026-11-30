# Base image
FROM nvidia/cuda:12.6.0-cudnn-runtime-ubuntu22.04 AS base

# Set noninteractive mode for apt
ENV DEBIAN_FRONTEND=noninteractive

# Update and install dependencies
RUN apt-get -o Acquire::AllowInsecureRepositories=true update && \
    apt-get install -y libxcb-xfixes0 libxcb-shape0 || true && \
    apt-get install -y --no-install-recommends ffmpeg || true && \
    apt --fix-broken install -y && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Copy requirements and install common dependencies
COPY requirements.txt /tmp/

# Install pip
RUN curl https://bootstrap.pypa.io/get-pip.py | python3 - && \
    pip install --root-user-action=ignore --no-cache-dir -r /tmp/requirements.txt && \
    pip install --root-user-action=ignore --no-cache-dir \
        "fastapi[standard]>=0.115.8" \
        "uvicorn[standard]>=0.33.0" \
        "cryptography>=43.0.0" \
        "ruamel.yaml>=0.18.10" \
        "tomli>=2.2.1" \
        "cartesia>=2.0.0" \
        "elevenlabs>=1.0.0" \
        "gradio-client>=2.0.2" \
        "python-docx>=1.1.2" \
        "openpyxl>=3.1.5" \
        "reportlab>=4.2.5" \
        "python-pptx>=1.0.2" \
        "pymupdf>=1.24.0" \
        "rapidocr-onnxruntime>=1.3.0" \
        funasr modelscope huggingface_hub pywhispercpp torch torchaudio edge-tts azure-cognitiveservices-speech py3-tts

# MeloTTS installation
WORKDIR /opt/MeloTTS
RUN git clone https://github.com/myshell-ai/MeloTTS.git /opt/MeloTTS && \
    pip install --root-user-action=ignore --no-cache-dir -e . && \
    python3 -m unidic download && \
    python3 melo/init_downloads.py

# Whisper variant
FROM base AS whisper
ARG INSTALL_WHISPER=false
ARG INSTALL_ORIGINAL_WHISPER=false
RUN if [ "$INSTALL_WHISPER" = "true" ] || [ "$INSTALL_ORIGINAL_WHISPER" = "true" ]; then \
        pip install --root-user-action=ignore --no-cache-dir openai-whisper; \
    fi

# Bark variant
FROM whisper AS bark
ARG INSTALL_BARK=false
RUN if [ "$INSTALL_BARK" = "true" ]; then \
        pip install --root-user-action=ignore --no-cache-dir git+https://github.com/suno-ai/bark.git; \
    fi

# Final image
FROM bark AS final

# Copy application code to the container
COPY . /app

# Set working directory
WORKDIR /app

# Default to binding on all interfaces inside Docker
ENV OLV_HOST=0.0.0.0 \
    OLV_PORT=12393

# Expose port 12393 (the new default port)
EXPOSE 12393

CMD ["python3", "run_server.py"]
