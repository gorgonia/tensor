//go:build !sse || !amd64

package tensor

// supportsUnaligned is true if the vectorized functions can be used from any element of a tensor.
const supportsUnaligned = true
