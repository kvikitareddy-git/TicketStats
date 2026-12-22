# Red Hat Universal Base Image; OpenShift allows arbitrary runtime UIDs.
FROM registry.access.redhat.com/ubi9/python-312:latest
WORKDIR /opt/app-root/src
COPY --chown=1001:0 requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY --chown=1001:0 supportlab ./supportlab
COPY --chown=1001:0 sql ./sql
COPY --chown=1001:0 knowledge ./knowledge
RUN python -m supportlab.data && python -m supportlab.analytics && python -m supportlab.diagnostics
EXPOSE 8080
ENV PYTHONDONTWRITEBYTECODE=1
USER 1001
CMD ["python", "-m", "uvicorn", "supportlab.api:app", "--host", "0.0.0.0", "--port", "8080"]
