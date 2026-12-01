# Production lightweight ONNX Runtime inference container for CELL-PINN (no PyTorch required)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CELL_PINN_MODEL_PATH=/app/outputs/models/cell_pinn_fp32.onnx \
    ORT_INTRA_OP_THREADS=4

WORKDIR /app

# Install minimal runtime inference dependencies only
RUN pip install --no-cache-dir \
    fastapi>=0.115 \
    "uvicorn[standard]>=0.30" \
    onnxruntime>=1.17 \
    numpy>=1.26 \
    pydantic>=2.7

COPY api/ /app/api/
COPY outputs/models/cell_pinn_fp32.onnx /app/outputs/models/cell_pinn_fp32.onnx
COPY outputs/models/cell_pinn_int8.onnx /app/outputs/models/cell_pinn_int8.onnx
COPY outputs/models/ood_preprocessor.json /app/outputs/models/ood_preprocessor.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
