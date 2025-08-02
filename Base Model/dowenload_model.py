from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat",
    local_dir="tinyllama-chat",
    local_dir_use_symlinks=False
)
