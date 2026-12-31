//go:build !noasm

package gemm

import (
	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/gonum"
)

// Default is the fastest BLAS in Go for this architecture. Gonum has loops in assembly for AMD64, which are faster than the ones of
// this package that are in Go. So only the products of matrices for which there is a kernel are different.
type Default struct{ gonum.Implementation }

// Sgemm calculates c = alpha * a * b + beta * c.
func (g Default) Sgemm(tA, tB blas.Transpose, m, n, k int, alpha float32, a []float32, lda int, b []float32, ldb int, beta float32, c []float32, ldc int) {
	if !tryPanels(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) {
		g.Implementation.Sgemm(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
	}
}
