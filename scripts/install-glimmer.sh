#!/bin/sh
# Install a private runtime without replacing the user's regular Sushi command.
set -eu
cd "$(dirname "$0")/.."
root="$HOME/.local/share/sushi-glimmer"
bin="$HOME/.local/bin/sushi-glimmer"
if [ -e "$bin" ] && ! grep -q '^# Sushi Glimmer local launcher$' "$bin"; then
    echo "Refusing to replace $bin" >&2
    exit 1
fi
zig-out/bin/sushi glimmer --help 2>&1 | grep -q -- '--check-tokenizer'
mkdir -p "$root/zig-out/bin" "$root/lib/mlx/lib" "$(dirname "$bin")"
for name in libmlx.dylib libmlxc.dylib libjaccl.dylib mlx.metallib sushi.metallib; do
    cp -p "lib/mlx/lib/$name" "$root/lib/mlx/lib/"
done
install -m 755 zig-out/bin/sushi "$root/zig-out/bin/sushi"
muse="${MUSE_PYTHON:-$HOME/.local/share/uv/tools/muse-inference/bin/python}"
"$muse" -c 'from importlib.metadata import version; assert version("muse-inference") == "0.1.0rc7"'
if [ ! -x "$root/venv/bin/python" ]; then uv venv --python 3.12 "$root/venv"; fi
uv pip install --python "$root/venv/bin/python" mlx==0.33.0 tokenizers==0.23.3 numpy==2.5.5 pillow==13.0.0 av==19.1.0
mkdir -p "$root/full"
install -m 644 src/glimmer/full/*.py "$root/full/"
install -m 755 src/glimmer/full/worker "$root/full/"
cat >"$bin" <<'EOF'
#!/bin/sh
# Sushi Glimmer local launcher
exe="$HOME/.local/share/sushi-glimmer/zig-out/bin/sushi"
case "${1:-}" in
    --native-text) shift ;;
    --check-tokenizer) ;;
    *) exec "${MUSE_PYTHON:-$HOME/.local/share/uv/tools/muse-inference/bin/python}" "$HOME/.local/share/sushi-glimmer/full/server.py" "$@" ;;
esac
exec "$exe" glimmer --model "$HOME/.sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4" "$@"
EOF
chmod 755 "$bin"
echo "$bin"
