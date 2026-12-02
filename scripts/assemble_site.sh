#!/usr/bin/env bash
# Assemble the GitHub Pages site from built parts:
#
#   _site/index.html, img/,  the landing page and the performance page
#   performance/             (.github/pages; `calib-bench suite pages-perf`
#                            regenerates performance/data.json)
#   _site/book/              the mdBook (`mdbook build book`)
#   _site/api/               rustdoc (`cargo doc --workspace --all-features --no-deps`)
#   _site/demo/              the read-only Studio demo (`bun run build:demo`), if built
#   _site/<page>.html        a redirect from each book page's old URL at the
#                            site root to book/<page>.html
#   _site/404.html           the book's 404 page, served for any missing path
#   _site/.nojekyll          serve rustdoc's _-prefixed files verbatim
#
# Usage: scripts/assemble_site.sh [OUT_DIR]   (default: _site, at the repo root)
#
# The site is assembled outside `target/`: CI restores `target/` from a cache,
# and copying into a directory left over from an earlier run nests the copy
# (`target/site/book/book/`), which turns every link into a 404.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:-$root/_site}"
book="$root/book/book"
doc="${CARGO_TARGET_DIR:-$root/target}/doc"

for d in "$book" "$doc/vision_calibration"; do
    [ -d "$d" ] || { echo "assemble_site: missing $d (build the book and rustdoc first)" >&2; exit 1; }
done

rm -rf "$out"
mkdir -p "$out/book" "$out/api"

# Landing page.
cp -R "$root/.github/pages/." "$out/"

# The book at /book/.
cp -R "$book/." "$out/book/"

# rustdoc at /api/, its index forwarding to the facade crate.
cp -R "$doc/." "$out/api/"
cat > "$out/api/index.html" <<'EOF'
<!doctype html><meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=vision_calibration/index.html">
<link rel="canonical" href="vision_calibration/index.html">
<a href="vision_calibration/index.html">vision_calibration API reference</a>
EOF

# The book's 404 page serves every missing path (its `site-url` makes its
# links absolute).
cp "$book/404.html" "$out/404.html"

# The book used to sit at the site root: keep each page's old URL working.
# Skipped: index.html (the landing page now), 404.html (copied above) and
# toc.html (mdBook's no-JavaScript sidebar frame, never linked to).
(cd "$book" && find . -name '*.html' -type f | sed 's|^\./||' | LC_ALL=C sort) |
while IFS= read -r rel; do
    case "$rel" in
        index.html | 404.html | toc.html) continue ;;
    esac
    # One `../` per directory level of the old path climbs back to the root.
    up=""
    rest="$rel"
    while [ "${rest#*/}" != "$rest" ]; do
        up="../$up"
        rest="${rest#*/}"
    done
    target="${up}book/$rel"
    mkdir -p "$out/$(dirname "$rel")"
    cat > "$out/$rel" <<EOF
<!doctype html><meta charset="utf-8">
<title>Moved</title>
<link rel="canonical" href="$target">
<meta http-equiv="refresh" content="0; url=$target">
<script>location.replace("$target" + location.hash);</script>
<p>This page moved to <a href="$target">$target</a>.</p>
EOF
done

# The read-only Studio demo at /demo/ (`bun run build:demo` in apps/studio),
# when it was built.
demo="$root/apps/studio/dist-demo"
if [ -d "$demo" ]; then
    mkdir -p "$out/demo"
    cp -R "$demo/." "$out/demo/"
else
    echo "assemble_site: no $demo, so no demo (bun run build:demo in apps/studio)" >&2
fi

touch "$out/.nojekyll"
echo "assembled $out"
