#!/bin/sh
# Install the native build privately, without replacing Homebrew Sushi.
set -eu
cd "$(dirname "$0")/.."
root="$HOME/.local/share/sushi-glimmer"
bin="$HOME/.local/bin/sushi-glimmer"
if [ -e "$bin" ] && ! grep -q '^# Sushi Glimmer local launcher$' "$bin"; then
    echo "Refusing to replace $bin" >&2
    exit 1
fi
zig-out/bin/sushi glimmer --help 2>&1 | grep -q -- '--no-helion'
test -f zig-out/bin/libsushi_glimmer.dylib
mkdir -p "$root/zig-out/bin" "$root/lib/mlx/lib" "$root/licenses" "$root/lib/glimmer/mlx/lib" "$(dirname "$bin")"
for name in libmlx.dylib libmlxc.dylib libjaccl.dylib mlx.metallib sushi.metallib; do
    install -m 755 "lib/mlx/lib/$name" "$root/lib/mlx/lib/$name"
done
for name in libmlx_glimmer.dylib libjaccl_glimmer.dylib mlx.metallib; do
    install -m 755 "lib/glimmer/mlx/lib/$name" "$root/lib/glimmer/mlx/lib/$name"
done
for name in sushi libsushi_glimmer.dylib; do
    install -m 755 "zig-out/bin/$name" "$root/zig-out/bin/$name"
done
install -m 644 lib/glimmer/LICENSE "$root/licenses/ExecuTorch"
install -m 644 lib/glimmer/LICENSE.MIT "$root/licenses/nlohmann-json"
install -m 644 lib/glimmer/mlx/LICENSE "$root/licenses/MLX-native"
install -m 644 lib/glimmer/mlx/LICENSE.metal "$root/licenses/MLX-metal"
install -m 644 lib/mlx-src/LICENSE "$root/licenses/MLX"
if [ -f LICENSE ]; then install -m 644 LICENSE "$root/licenses/Sushi"; fi
install -m 644 NOTICE "$root/licenses/NOTICE"
model="${GLIMMER_MODEL:-$HOME/.sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4}"
for name in LICENSE USAGE_POLICY.md; do
    if [ -f "$model/$name" ]; then install -m 644 "$model/$name" "$root/licenses/Glimmer-$name"; fi
done
tmp=$(mktemp "$bin.XXXXXX")
trap 'rm -f "$tmp"' EXIT
cat >"$tmp" <<'EOF'
#!/bin/sh
# Sushi Glimmer local launcher
set -eu
exe="$HOME/.local/share/sushi-glimmer/zig-out/bin/sushi"
case "${1:-}" in
    --help|-h) exec "$exe" glimmer --help ;;
esac
exec "$exe" glimmer --model "${GLIMMER_MODEL:-$HOME/.sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4}" "$@"
EOF
chmod 755 "$tmp"
mv -f "$tmp" "$bin"
echo "$bin"
