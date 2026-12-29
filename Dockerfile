# Replication image for "Gaze-Guided Task Decomposition for Imitation Learning in Robotic Manipulation" (IROS 2025).
# Build:            docker build -t gazetaskdecomp:demo .
# Demo (no data):   docker run --rm --init --network none gazetaskdecomp:demo
# With the authors' recordings (7 GB, see README; example_demo*.h5 in <data>), add --gpus all for the GPU:
#   docker run --rm --init --gpus all --network none -v <data>:/data:ro -v <out>:/out gazetaskdecomp:demo \
#     python docker/run_notebook.py --data /data --out /out --device cuda:0
FROM python:3.10-slim-bookworm
ENV PYTHONUNBUFFERED=1 HF_HOME=/opt/hf MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl
RUN pip install --no-cache-dir "numpy==1.26.4" "pillow==10.4.0" "h5py==3.11.0" "matplotlib==3.9.0" \
      "torch==2.3.0+cu118" "torchvision==0.18.0+cu118" "open_clip_torch==2.26.1" "huggingface_hub==0.24.7" \
      --extra-index-url https://download.pytorch.org/whl/cu118
# CLIP ViT-B-32 laion2b_s34b_b79k (MIT licence, 605 MB)
RUN python -c "import open_clip; open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')" \
    && chmod -R a+rX /opt/hf
ENV HF_HUB_OFFLINE=1
WORKDIR /repo
COPY . /repo
RUN useradd -m -u 1001 demo && mkdir -p /out && chown demo /out
USER demo
CMD ["timeout", "280", "python", "docker/demo.py"]
