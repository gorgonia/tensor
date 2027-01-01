// Package gemm multiplies matrices and vectors faster than Gonum on ARM64, and matrices of float32 on AMD64.
//
// Gonum has no loops in assembly for ARM64 (https://github.com/gonum/gonum/issues/1200). It has them for AMD64, but they use SSE, and
// it doesn't copy the matrices to the order in which they are read, which is what makes large products fast.
package gemm

import (
	"gonum.org/v1/gonum/blas"
)

// minSide is the number of rows and columns of the result from which multiply is faster than Gonum.
const minSide = 8

// Implementation is a BLAS that does everything with Gonum, except most products of real matrices and vectors.
//
// AMD64 does not have enough registers for the loops of this package, so they are slower than Gonum there. Use Default to get
// the fastest of both.
type Implementation struct{ Gonum }

// Limit returns a BLAS that uses up to n processors at the same time, or less if g has a lower limit. A limit of 0 is none.
func (g Implementation) Limit(n int) BLAS { return Implementation{g.limit(n)} }

// Sgemm calculates c = alpha * a * b + beta * c.
func (g Implementation) Sgemm(tA, tB blas.Transpose, m, n, k int, alpha float32, a []float32, lda int, b []float32, ldb int, beta float32, c []float32, ldc int) {
	if tryPanels(g.procs(), tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) {
		return
	}
	if !tryMultiply(g.procs(), tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) {
		g.Gonum.Sgemm(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
	}
}

// tryPanels calculates c = alpha * a * b + beta * c with the kernel in assembly, unless that is slower or the arguments are invalid.
func tryPanels(maxProcs int, tA, tB blas.Transpose, m, n, k int, alpha float32, a []float32, lda int, b []float32, ldb int, beta float32, c []float32, ldc int) bool {
	if !usePanels(tB != blas.NoTrans, m, n, k) || !fits(tA, m, k, len(a), lda) || !fits(tB, k, n, len(b), ldb) || !fits(blas.NoTrans, m, n, len(c), ldc) {
		return false
	}
	multiplyPanels(maxProcs, m, n, k, alpha, panelSource{a, lda, tA != blas.NoTrans}, panelSource{b, ldb, tB != blas.NoTrans}, beta, c, ldc)
	return true
}

// Dgemm calculates c = alpha * a * b + beta * c.
func (g Implementation) Dgemm(tA, tB blas.Transpose, m, n, k int, alpha float64, a []float64, lda int, b []float64, ldb int, beta float64, c []float64, ldc int) {
	if !tryMultiply(g.procs(), tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) {
		g.Gonum.Dgemm(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
	}
}

// tryMultiply calculates c = a * b, unless Gonum has to do it. That is the case for small results, for other values of alpha
// and beta, and for invalid arguments, for which Gonum panics.
func tryMultiply[T float32 | float64](procs int, tA, tB blas.Transpose, m, n, k int, alpha T, a []T, lda int, b []T, ldb int, beta T, c []T, ldc int) bool {
	if alpha != 1 || beta != 0 || m < minSide || n < minSide || k < 1 {
		return false
	}
	if !fits(tA, m, k, len(a), lda) || !fits(tB, k, n, len(b), ldb) || !fits(blas.NoTrans, m, n, len(c), ldc) {
		return false
	}
	multiply(procs, m, n, k, newOperand(a, lda, tA != blas.NoTrans), newOperand(b, ldb, tB != blas.NoTrans), c, ldc)
	return true
}

// fits returns true if a matrix that has rows and cols after transposing it is inside of a slice.
func fits(trans blas.Transpose, rows, cols, length, stride int) bool {
	switch trans {
	case blas.NoTrans:
	case blas.Trans, blas.ConjTrans:
		rows, cols = cols, rows
	default:
		return false
	}
	return stride >= cols && length >= (rows-1)*stride+cols
}
