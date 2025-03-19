apt-get update
apt-get install -y vim
apt-get install -y tmux

pip install uv
uv sync --no-install-package flash-attn
uv pip install flash-attn --no-build-isolation

# Start the uv venv
source .venv/bin/activate