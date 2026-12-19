#!/usr/bin/env bash

set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
module_state_before=$(git -C "$root" hash-object go.mod go.sum)

# The preview proves the Vulkan ABI. Default registration now also includes
# GLES and the software backend (ADR-083), so the audited binary opts both out;
# the default build is compiled separately to prove it still works.
vulkan_only_tags="wgpu_nogles,wgpu_nosoftware"

goffi_module=github.com/trogonengine/goffi
# Ignore parent workspaces so the preview uses the checked-in goffi pin.
goffi_format='{{.Version}}{{with .Replace}} => {{.Path}}@{{.Version}}{{end}}'
goffi_version=$(cd "$root" && GOWORK=off go list -m -f "$goffi_format" "$goffi_module")
# The fork has its own module path, so a pin is a plain version: no replacement.
if [[ "$goffi_version" != v?* || "$goffi_version" == *" => "* ]]; then
	echo "expected a versioned TrogonEngine goffi pin without a replacement, got $goffi_version" >&2
	exit 1
fi
(
	cd "$root"
	GOWORK=off go mod download "$goffi_module"
)

: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to Android NDK r29}"
if ! grep -q '^Pkg.Revision = 29\.' "$ANDROID_NDK_HOME/source.properties"; then
	echo "Android NDK r29 is required" >&2
	exit 1
fi

readelf_path=$(find "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" -path '*/bin/llvm-readelf' \( -type f -o -type l \) -print -quit)
clang_path=$(find "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" -path '*/bin/aarch64-linux-android29-clang' \( -type f -o -type l \) -print -quit)
if [[ -z "$readelf_path" || -z "$clang_path" ]]; then
	echo "NDK r29 llvm-readelf or API 29 arm64 clang was not found" >&2
	exit 1
fi
"$clang_path" -std=c11 -fsyntax-only "$root/scripts/testdata/android_arm64_vulkan_abi.c"

tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

audit_source_selection() {
	local cgo=$1
	local vulkan_files
	local backend_files
	local dependencies="$tmpdir/android-arm64-cgo$cgo.deps"
	local -a env_args=(
		"GOWORK=off"
		"GOOS=android"
		"GOARCH=arm64"
		"CGO_ENABLED=$cgo"
	)
	if [[ "$cgo" == 1 ]]; then
		env_args+=("CC=$clang_path")
	fi

	vulkan_files=$(cd "$root" && env "${env_args[@]}" go list -f '{{.GoFiles}}' ./internal/hal/vulkan)
	backend_files=$(cd "$root" && env "${env_args[@]}" go list -f '{{.GoFiles}}' ./internal/hal/allbackends)
	for file in api_android.go init_android.go platform_android.go; do
		grep -q "$file" <<<"$vulkan_files"
	done
	if grep -Eq 'api_linux\.go|platform_state_default\.go|(^|[^[:alnum:]_])init\.go([^[:alnum:]_]|$)' <<<"$vulkan_files"; then
		echo "Android selected a desktop Vulkan source: $vulkan_files" >&2
		exit 1
	fi
	grep -q 'register_android.go' <<<"$backend_files"
	if grep -Eq 'register(_linux)?\.go' <<<"$backend_files"; then
		echo "Android selected a desktop/fallback backend source: $backend_files" >&2
		exit 1
	fi

	(cd "$root" && env "${env_args[@]}" go list -tags "$vulkan_only_tags" -deps ./examples/triangle-headless) >"$dependencies"
	if grep -Eq 'github.com/trogonengine/gpu/internal/hal/(gles|software)$' "$dependencies"; then
		echo "the Vulkan-only Android dependency graph contains a GLES or software fallback" >&2
		exit 1
	fi
	# The default graph now includes both by design (ADR-083); prove it builds.
	(cd "$root" && env "${env_args[@]}" go list -deps ./examples/triangle-headless) >/dev/null
}

audit_elf() {
	local binary=$1
	local label=$2
	local expected_loader=$3
	local dynamic="$tmpdir/$label.dynamic"
	local strings_file="$tmpdir/$label.strings"

	"$readelf_path" -d "$binary" >"$dynamic"
	strings -a "$binary" >"$strings_file"

	grep -Eq 'Shared library: \[libc\.so\]' "$dynamic"
	grep -Eq 'Shared library: \[libdl\.so\]' "$dynamic"
	grep -q "$expected_loader" "$strings_file"

	if grep -Eq 'Shared library: \[[^]]*\.so\.[0-9]|Shared library: \[libpthread' "$dynamic"; then
		echo "$label contains a glibc-style or standalone pthread dependency" >&2
		cat "$dynamic" >&2
		exit 1
	fi
	if grep -Eq 'GLIBC_|__errno_location|libX11|libwayland-client|libEGL|libGLESv2' "$strings_file"; then
		echo "$label contains a forbidden non-Bionic/desktop symbol or library" >&2
		exit 1
	fi
}

run_mode() {
	local cgo=$1
	local label="android-arm64-cgo$cgo"
	local native_binary="$tmpdir/$label-native"
	local -a env_args=(
		"GOWORK=off"
		"GOOS=android"
		"GOARCH=arm64"
		"CGO_ENABLED=$cgo"
	)
	if [[ "$cgo" == 1 ]]; then
		env_args+=("CC=$clang_path")
	fi

	audit_source_selection "$cgo"
	(
		cd "$root"
		env "${env_args[@]}" go test -exec=true ./...
		env "${env_args[@]}" go build -tags "$vulkan_only_tags" -o "$native_binary" ./examples/triangle-headless
		env "${env_args[@]}" go build -o "$tmpdir/$label-default" ./examples/triangle-headless
	)
	audit_elf "$native_binary" "$label-native" 'libvulkan.so'
}

run_mode 0
run_mode 1

if [[ -e "$root/go.work" || -e "$root/go.work.sum" ]]; then
	echo "preview proof must not leave a committed/local workspace in the WGPU tree" >&2
	exit 1
fi
module_state_after=$(git -C "$root" hash-object go.mod go.sum)
if [[ "$module_state_after" != "$module_state_before" ]]; then
	echo "preview proof modified go.mod or go.sum" >&2
	exit 1
fi
echo "Android arm64 native checks passed with goffi $goffi_version"
