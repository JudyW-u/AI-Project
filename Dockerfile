FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

# Prebuild the C++ engine so runtime doesn't depend on a compiler.
RUN g++ -std=c++17 -O2 -pthread /app/engine.cpp/engine.cpp -o /app/ui.py/engine_autobuild \
    && chmod +x /app/ui.py/engine_autobuild

EXPOSE 7860

CMD ["python", "/app/ui.py/web_ui.py", "--host", "0.0.0.0", "--port", "7860"]
