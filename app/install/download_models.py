"""One-time model download. This is the only step that uses the network.
usage: download_models.py [--with-7b] [--no-minutes] [--check]
       download_models.py --model REPO [--model REPO ...]     any MLX model from Hugging Face, e.g.
           --model mlx-community/parakeet-tdt-0.6b-v3   (then pick it in the app: 설정 > 모델)"""
import glob, os, sys

REQUIRED = [("음성 인식", "mlx-community/Qwen3-ASR-1.7B-4bit", 1.5),
            ("번역 (빠름)", "mlx-community/Hy-MT2-1.8B-4bit", 1.0)]
MINUTES = [("회의록", "mlx-community/gemma-4-26b-a4b-it-4bit", 15.4)]
SPEAKER = "aufklarer/SpeechBrain-ECAPA-VoxCeleb-20M-MLX"       # voice embeddings for telling speakers apart, 40 MB
BIG_MT = [("번역 (정확)", "mlx-community/Hy-MT2-7B-4bit", 4.5)]


def have(repo):
    hub = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))
    for snap in glob.glob(os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots", "*")):
        files = os.listdir(snap)
        if "config.json" in files and any(f.endswith(".safetensors") for f in files) \
                and all(os.path.exists(os.path.join(snap, f)) for f in files):
            return True
    return False


def have_speaker():
    hub = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))
    return bool(glob.glob(os.path.join(hub, "models--" + SPEAKER.replace("/", "--"), "snapshots", "*", "model.safetensors")))


def main():
    extra = [sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--model"]
    if extra:
        from huggingface_hub import snapshot_download
        for repo in extra:
            print(f"내려받는 중: {repo}", flush=True)
            snapshot_download(repo)
            print("완료" if have(repo) else "받았지만 MLX 모델 형식(config.json + safetensors)이 아닐 수 있습니다", repo)
        return
    want = list(REQUIRED)
    if "--no-minutes" not in sys.argv:
        want += MINUTES
    if "--with-7b" in sys.argv:
        want += BIG_MT
    if "--check" in sys.argv:
        for name, repo, gb in REQUIRED + MINUTES + BIG_MT:
            print(f"{'있음' if have(repo) else '없음'}  {name:12s} {repo}")
        print(f"{'있음' if have_speaker() else '없음'}  {'화자 구분':12s} {SPEAKER}")
        return
    from huggingface_hub import snapshot_download
    for name, repo, gb in want:
        if have(repo):
            print(f"이미 있음: {name} ({repo})")
            continue
        print(f"내려받는 중: {name} ({repo}, 약 {gb} GB)", flush=True)
        snapshot_download(repo)
    if have_speaker():
        print(f"이미 있음: 화자 구분 ({SPEAKER})")
    else:
        from huggingface_hub import hf_hub_download
        print(f"내려받는 중: 화자 구분 ({SPEAKER}, 40 MB)", flush=True)
        try:
            hf_hub_download(SPEAKER, "model.safetensors")     # weights only
        except Exception as e:
            print("화자 구분 모델을 받지 못했습니다. 화자 구분 없이 동작합니다:", e)
    missing = [repo for _, repo, _ in want if not have(repo)]
    if missing:
        sys.exit("내려받지 못한 모델: " + ", ".join(missing))
    print("모델 준비 완료")


if __name__ == "__main__":
    main()
