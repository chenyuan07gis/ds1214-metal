#!/bin/zsh -f
set -eu
cd "${0:A:h}"
file=$(/usr/bin/osascript -e 'POSIX path of (choose file with prompt "选择本地 UTF-8 文本。首次部署可能下载约 477 GiB 权重。Select a local input. A fresh install downloads ~477 GiB.")') || exit 0
exec ./ds1214 deploy --prompt "$file"
