#!/bin/sh
# Add a sushi-glimmer command that runs this checkout's build. Homebrew Sushi is untouched.
set -eu
cd "$(dirname "$0")/.."
exe="$(pwd -P)/zig-out/bin/sushi"
bin="$HOME/.local/bin/sushi-glimmer"
if [ -e "$bin" ] && ! grep -q '^# Sushi Glimmer local launcher$' "$bin"; then
    echo "Refusing to replace $bin" >&2
    exit 1
fi
"$exe" glimmer --help 2>&1 | grep -q -- '--no-helion'
test -f zig-out/bin/libsushi_glimmer.dylib
mkdir -p "$(dirname "$bin")"
tmp=$(mktemp "$bin.XXXXXX")
trap 'rm -f "$tmp"' EXIT
quoted=$(printf '%s' "$exe" | sed "s/'/'\\\\''/g")
{
    printf '#!/bin/sh\n# Sushi Glimmer local launcher\nset -eu\n'
    printf "exe='%s'\n" "$quoted"
    cat <<'EOF'
case "${1:-}" in
    --help|-h) exec "$exe" glimmer --help ;;
esac
exec "$exe" glimmer --model "${GLIMMER_MODEL:-$HOME/.sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4}" "$@"
EOF
} >"$tmp"
chmod 755 "$tmp"
mv -f "$tmp" "$bin"
echo "$bin"
