# NOT BUILT OR TESTED: the Docker daemon was not available on the development machine.
# The image holds code and dependencies only. Data (data/), checkpoints (checkpoints/) and the
# Hugging Face cache are mounted from the host. GPU use needs the NVIDIA container toolkit; without it use --cpu.
FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY schemas ./schemas
COPY tests ./tests
ENV PYTHONUNBUFFERED=1
EXPOSE 8765
# The app binds to 127.0.0.1 only; for a container, publish with --network host or edit the bind address on purpose.
CMD ["python", "-I", "scripts/run_app.py"]
