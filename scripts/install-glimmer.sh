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
cat >"$bin" <<'EOF'
#!/bin/sh
# Sushi Glimmer local launcher
exe="$HOME/.local/share/sushi-glimmer/zig-out/bin/sushi"
if [ "${1:-}" = "--help" ]; then exec "$exe" glimmer --help; fi
exec "$exe" glimmer --model "$HOME/.sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4" "$@"
EOF
chmod 755 "$bin"
echo "$bin"
