"""Print the licence tag of the third-party Hub repos the open-ended eval and the round-4 data use."""
import warnings

warnings.filterwarnings("ignore")
from huggingface_hub import HfApi  # noqa: E402

api = HfApi()
for kind, repo in (("dataset", "yimingzhang/novelty-bench"), ("model", "yimingzhang/deberta-v3-large-generation-similarity"),
                   ("model", "microsoft/deberta-v3-large"), ("model", "BAAI/bge-small-en-v1.5"),
                   ("model", "sentence-transformers/all-MiniLM-L6-v2"), ("model", "Qwen/Qwen3-32B"),
                   ("model", "Qwen/Qwen3-14B"), ("dataset", "allenai/WildChat-1M"), ("dataset", "allenai/WildChat")):
    try:
        info = api.dataset_info(repo) if kind == "dataset" else api.model_info(repo)
        cd = info.card_data.to_dict() if info.card_data else {}
        tags = [t for t in (info.tags or []) if t.startswith("license:")]
        print(f"{repo:55s} {cd.get('license')!s:15s} {tags}")
    except Exception as e:  # noqa: BLE001
        print(f"{repo:55s} ERROR {type(e).__name__}: {str(e)[:80]}")
