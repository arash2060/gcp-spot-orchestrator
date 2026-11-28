FROM gcr.io/google.com/cloudsdktool/google-cloud-cli:slim

WORKDIR /app
COPY pyproject.toml README.md /app/
COPY spot_orchestrator /app/spot_orchestrator

RUN pip3 install --no-cache-dir --break-system-packages .

ENV PORT=8080
EXPOSE 8080

CMD ["python3", "-m", "spot_orchestrator.server"]
