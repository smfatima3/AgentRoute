FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends iproute2 tcpdump && rm -rf /var/lib/apt/lists/*
COPY receiver.py /opt/agentroute/receiver.py
ENTRYPOINT ["python","-u","/opt/agentroute/receiver.py"]
