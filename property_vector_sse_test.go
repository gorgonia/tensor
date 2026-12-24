//go:build sse && !avx

package tensor

// vectorTag is the build tag that selects the assembly of vecf32 and vecf64.
const vectorTag = "sse"
