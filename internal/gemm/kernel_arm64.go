//go:build arm64 && !noasm

package gemm

// hasKernel is true if there is a kernel in assembly.
const hasKernel = true

// kernel adds the product of a panel of a (8×k, by columns) and a panel of b (k×12, by rows) to c, of which the rows are ldc elements apart.
// k can't be 0.
//
//go:noescape
func kernel(k int, a, b, c *float32, ldc int)
