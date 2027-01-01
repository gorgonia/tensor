//go:build !noasm

package gemm

import "gonum.org/v1/gonum/blas"

// Default is the fastest BLAS in Go for this architecture. Gonum has loops in assembly for AMD64, which are faster than the ones of
// this package that are in Go. So only the products of matrices for which there is a kernel are different.
type Default struct{ Gonum }

// Limit returns a BLAS that uses up to n processors at the same time, or less if g has a lower limit. A limit of 0 is none.
func (g Default) Limit(n int) BLAS { return Default{g.limit(n)} }

// Sgemm calculates c = alpha * a * b + beta * c.
func (g Default) Sgemm(tA, tB blas.Transpose, m, n, k int, alpha float32, a []float32, lda int, b []float32, ldb int, beta float32, c []float32, ldc int) {
	if !tryPanels(g.procs(), tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) {
		g.Gonum.Sgemm(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
	}
}
