#!/bin/bash
# Installs LiveCaption into ~/LiveCaption (override with LIVECAPTION_HOME).
#   ./install.sh              environment + app + models (ASR, fast translation, minutes)
#   ./install.sh --with-7b    also the 7B translation model
#   ./install.sh --no-minutes skip the 15 GB minutes model
#   ./install.sh --no-models  do not download anything from Hugging Face (copy models yourself)
# Network is used only here (Python packages and model files). The app and engine never use it.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"            # folder that holds install/, engine/, caption/
DEST="${LIVECAPTION_HOME:-$HOME/LiveCaption}"
MODEL_ARGS=(); MODELS=1
for a in "$@"; do
  case "$a" in
    --with-7b|--no-minutes) MODEL_ARGS+=("$a") ;;
    --no-models) MODELS=0 ;;
    *) echo "알 수 없는 옵션: $a"; exit 2 ;;
  esac
done

[ "$(uname -m)" = "arm64" ] || { echo "Apple Silicon 맥에서만 동작합니다."; exit 1; }
mkdir -p "$DEST/logs" "$DEST/sessions"

echo "== 1/4 Python 환경 ($DEST/venv)"
if [ ! -x "$DEST/venv/bin/python" ]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.12 "$DEST/venv"
  elif command -v python3.12 >/dev/null; then
    python3.12 -m venv "$DEST/venv"
  else
    echo "Python 3.12가 없습니다. uv(https://docs.astral.sh/uv/) 또는 Python 3.12를 먼저 설치한 뒤 다시 실행하세요."; exit 1
  fi
fi
if command -v uv >/dev/null; then
  uv pip install --python "$DEST/venv/bin/python" -r "$SRC/install/requirements.txt"
else
  "$DEST/venv/bin/python" -m pip install -r "$SRC/install/requirements.txt"
fi
# onnxruntime sends usage statistics to its vendor. Earlier versions of this installer put it in; take it out.
if "$DEST/venv/bin/python" -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('onnxruntime') else 1)"; then
  if command -v uv >/dev/null; then uv pip uninstall --python "$DEST/venv/bin/python" onnxruntime
  else "$DEST/venv/bin/python" -m pip uninstall -y onnxruntime; fi
fi

echo "== 2/4 엔진 복사 ($DEST/engine)"
mkdir -p "$DEST/engine" "$DEST/install/test"
cp "$SRC/engine/engine.py" "$SRC/engine/minutes.py" "$SRC/engine/suggest.py" "$DEST/engine/"
cp "$SRC/install/"*.py "$SRC/install/requirements.txt" "$DEST/install/"
cp "$SRC/install/test/"* "$DEST/install/test/" 2>/dev/null || true
[ -f "$DEST/glossary.tsv" ] || printf '# 한 줄에 하나씩. 단어만 적으면 인식 힌트, 단어<탭>번역어로 적으면 번역어도 고정\n' > "$DEST/glossary.tsv"

echo "== 3/4 앱 ($DEST/LiveCaption.app)"
# Build from source when the Command Line Tools are present; otherwise use the app built in advance.
if [ "${FORCE_PREBUILT:-0}" != 1 ] && xcode-select -p >/dev/null 2>&1 && xcrun -f swiftc >/dev/null 2>&1; then
  OUT="$DEST/LiveCaption.app" bash "$SRC/caption/build.sh"
elif [ -d "$SRC/prebuilt/LiveCaption.app" ]; then
  echo "Swift 컴파일러(Xcode Command Line Tools)가 없어 미리 빌드된 앱을 설치합니다."
  rm -rf "$DEST/LiveCaption.app"
  cp -R "$SRC/prebuilt/LiveCaption.app" "$DEST/LiveCaption.app"
  codesign --force --sign - "$DEST/LiveCaption.app" >/dev/null 2>&1 || true
  if xattr -p com.apple.quarantine "$DEST/LiveCaption.app" >/dev/null 2>&1; then
    echo "주의: 이 앱에는 '다른 곳에서 받은 파일' 표시가 붙어 있어 macOS가 처음 실행을 막을 수 있습니다."
    echo "      막히면 시스템 설정 > 개인정보 보호 및 보안 에서 '그래도 열기'를 직접 선택해야 합니다(회사 정책 확인)."
  fi
else
  echo "Swift 컴파일러도 없고 미리 빌드된 앱(prebuilt/LiveCaption.app)도 없습니다."; exit 1
fi

echo "== 4/4 모델"
if [ "$MODELS" = 1 ]; then
  "$DEST/venv/bin/python" "$DEST/install/download_models.py" ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}
else
  "$DEST/venv/bin/python" "$DEST/install/download_models.py" --check
fi

echo
echo "설치 완료. 점검:  $DEST/venv/bin/python $DEST/install/selfcheck.py --minutes"
echo "실행:            open $DEST/LiveCaption.app"
