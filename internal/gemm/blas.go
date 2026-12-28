// Package gemm multiplies matrices and vectors faster than Gonum on ARM64.
//
// Gonum has fast loops for AMD64 only (https://github.com/gonum/gonum/issues/1200). This package can be deleted when it has
// them for ARM64 too. Then the default BLAS of the tensor package has to be gonum.Implementation again.
package gemm

import (
	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/gonum"
)

// minSide is the number of rows and columns of the result from which multiply is faster than Gonum.
const minSide = 8

// usePanels returns whether the loop in assembly is faster, although the matrices have to be copied for it. It calculates blocks of
// mr×nr elements, so it is not if there are too few of them. The limits were measured on an Apple M5.
func usePanels(transB bool, m, n, k int) bool {
	switch {
	case !hasKernel || m < 4 || m*n < 32 || m*n*k < 4096:
		return false
	case n < nr && k < 8:
		return false
	case transB && m < 3*mr && n*k >= 1<<16:
		return false // copying b takes longer than what is gained with a few rows of a
	}
	return true
}

// Implementation is a BLAS that does everything with Gonum, except most products of real matrices and vectors.
//
// AMD64 does not have enough registers for the loops of this package, so they are slower than Gonum there. Use Default to get
// the fastest of both.
type Implementation struct{ gonum.Implementation }

// Sgemm calculates c = alpha * a * b + beta * c.
func (g Implementation) Sgemm(tA, tB blas.Transpose, m, n, k int, alpha float32, a []float32, lda int, b []float32, ldb int, beta float32, c []float32, ldc int) {
	if usePanels(tB != blas.NoTrans, m, n, k) && fits(tA, m, k, len(a), lda) && fits(tB, k, n, len(b), ldb) && fits(blas.NoTrans, m, n, len(c), ldc) {
		multiplyPanels(m, n, k, alpha, panelSource{a, lda, tA != blas.NoTrans}, panelSource{b, ldb, tB != blas.NoTrans}, beta, c, ldc)
		return
	}
	if !tryMultiply(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) {
		g.Implementation.Sgemm(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
	}
}

// Dgemm calculates c = alpha * a * b + beta * c.
func (g Implementation) Dgemm(tA, tB blas.Transpose, m, n, k int, alpha float64, a []float64, lda int, b []float64, ldb int, beta float64, c []float64, ldc int) {
	if !tryMultiply(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) {
		g.Implementation.Dgemm(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
	}
}

// tryMultiply calculates c = a * b, unless Gonum has to do it. That is the case for small results, for other values of alpha
// and beta, and for invalid arguments, for which Gonum panics.
func tryMultiply[T float32 | float64](tA, tB blas.Transpose, m, n, k int, alpha T, a []T, lda int, b []T, ldb int, beta T, c []T, ldc int) bool {
	if alpha != 1 || beta != 0 || m < minSide || n < minSide || k < 1 {
		return false
	}
	if !fits(tA, m, k, len(a), lda) || !fits(tB, k, n, len(b), ldb) || !fits(blas.NoTrans, m, n, len(c), ldc) {
		return false
	}
	multiply(m, n, k, newOperand(a, lda, tA != blas.NoTrans), newOperand(b, ldb, tB != blas.NoTrans), c, ldc)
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
