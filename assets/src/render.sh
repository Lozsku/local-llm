#!/usr/bin/env bash
# Re-render all README visuals into assets/.
# Requires: pip install manim ; brew install ffmpeg cairo pango pkg-config
set -euo pipefail
cd "$(dirname "$0")"
OUT=..
MEDIA=$(mktemp -d)

still() {  # scene, width, height, output name
  manim -s -r "$2,$3" --media_dir "$MEDIA" -o "$4" scenes.py "$1" >/dev/null
  cp "$(find "$MEDIA/images" -name "$4*.png" | head -1)" "$OUT/$4.png"
}

anim() {   # scene, width, height, output name, gif width
  manim -r "$2,$3" --fps 30 --media_dir "$MEDIA" -o "$4" scenes.py "$1" >/dev/null
  mp4=$(find "$MEDIA/videos" -name "$4.mp4" | head -1)
  ffmpeg -loglevel error -y -i "$mp4" -vf \
    "fps=20,scale=$5:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
    -loop 0 "$OUT/$4.gif"
}

anim  Hero           2400 750  hero            1200
anim  ExperimentLoop 900  900  experiment-loop 450
still Pipeline       3000 900  pipeline
still Tokenization   2600 1000 tokenization
still Architecture   2000 1200 architecture

rm -rf "$MEDIA"
ls -lh "$OUT"/*.png "$OUT"/*.gif
