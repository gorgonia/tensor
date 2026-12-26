//go:build sse && amd64

package tensor

// The SSE loops of vecf64 v0.9.0 crash if they add vectors that are not aligned to 16 bytes, so runs of elements in the middle
// of a tensor cannot use them. This file and alignment.go can be deleted when a version without that problem is used.
const supportsUnaligned = false
