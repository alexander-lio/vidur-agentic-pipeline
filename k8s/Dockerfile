FROM python:3.11-slim

RUN apt-get update && apt-get install -y git chromium && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
RUN git clone https://github.com/microsoft/vidur.git vidur
COPY scripts/ scripts/
COPY src/ src/

RUN pip install --no-cache-dir -e vidur/ \
    && pip install --no-cache-dir -r vidur/requirements.txt \
    && pip install --no-cache-dir matplotlib pandas numpy scikit-learn \
                                   fasteners ddsketch seaborn plotly kaleido

ENV WANDB_MODE=disabled
ENV PYTHONPATH=/workspace:/workspace/vidur
ENV CHROMIUM_FLAGS="--no-sandbox"

CMD ["bash", "scripts/run_expanded_sweep.sh"]
