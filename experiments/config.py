import pathlib

ROOT = pathlib.Path(__file__).parent.parent
DATA = ROOT / "data"
RAW = ROOT / "results" / "raw"

MODELS = {
    "0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}
SOB = ("interfaze-ai/sob", "c118e38abdef6a8e1beba183405c70b28ff7d5a8")
CORD = ("naver-clova-ix/cord-v2", "7f0115a4b758a71d6473b8d085751692da2fef98")

SIZES = {
    "sob": {"train": 1200, "val": 200, "test": 600},
    "cord": {"train": 500, "val": 100, "test": 100},
    "synth": {"train": 400, "val": 100, "test": 300},
}
MAX_PROMPT = 1380
MAX_NEW = 512
MAX_REASON = 128
