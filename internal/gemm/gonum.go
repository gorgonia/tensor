package gemm

import (
	"runtime"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/gonum"
)

// BLAS is the same interface as that of the tensor package.
type BLAS interface {
	blas.Float32
	blas.Float64
	blas.Complex64
	blas.Complex128
}

// Limiter is a BLAS that can have a limit for the number of processors that it uses.
type Limiter interface{ Limit(n int) BLAS }

// Gonum is the BLAS of Gonum with a limit for the number of processors that a product of matrices uses. Gonum always uses GOMAXPROCS.
type Gonum struct {
	gonum.Implementation

	maxProcs int // 0 if there is no limit
}

// Limit returns a BLAS that uses up to n processors at the same time, or less if g has a lower limit. A limit of 0 is none.
func (g Gonum) Limit(n int) BLAS { return g.limit(n) }

func (g Gonum) limit(n int) Gonum {
	if n > 0 && (g.maxProcs == 0 || n < g.maxProcs) {
		g.maxProcs = n
	}
	return g
}

func (g Gonum) procs() int {
	if n := runtime.GOMAXPROCS(0); g.maxProcs == 0 || n < g.maxProcs {
		return n
	}
	return g.maxProcs
}

// Gonum divides the matrices into squares of gonumBlock, and uses goroutines if the result has at least gonumParallel of them.
const (
	gonumBlock    = 64
	gonumParallel = 4
)

// blocks returns how many blocks of Gonum it takes for n rows or columns.
func blocks(n int) int { return (n + gonumBlock - 1) / gonumBlock }

// Sgemm calculates c = alpha * a * b + beta * c.
func (g Gonum) Sgemm(tA, tB blas.Transpose, m, n, k int, alpha float32, a []float32, lda int, b []float32, ldb int, beta float32, c []float32, ldc int) {
	if g.maxProcs == 0 || !inParts(g.procs(), g.Implementation.Sgemm, tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) {
		g.Implementation.Sgemm(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
	}
}

// Dgemm calculates c = alpha * a * b + beta * c.
func (g Gonum) Dgemm(tA, tB blas.Transpose, m, n, k int, alpha float64, a []float64, lda int, b []float64, ldb int, beta float64, c []float64, ldc int) {
	if g.maxProcs == 0 || !inParts(g.procs(), g.Implementation.Dgemm, tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) {
		g.Implementation.Dgemm(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
	}
}

// inParts calls gemm for parts that are so small that it doesn't use goroutines, with up to procs of them at the same time. They are added
// in the same order as Gonum does it, so the result is the same. It returns false if Gonum wouldn't use goroutines, and for invalid
// arguments, for which Gonum panics.
func inParts[T float32 | float64](procs int, gemm func(tA, tB blas.Transpose, m, n, k int, alpha T, a []T, lda int, b []T, ldb int, beta T, c []T, ldc int),
	tA, tB blas.Transpose, m, n, k int, alpha T, a []T, lda int, b []T, ldb int, beta T, c []T, ldc int) bool {
	if m < 1 || n < 1 || k < 1 || blocks(m)*blocks(n) < gonumParallel ||
		!fits(tA, m, k, len(a), lda) || !fits(tB, k, n, len(b), ldb) || !fits(blas.NoTrans, m, n, len(c), ldc) {
		return false
	}
	opA, opB := newOperand(a, lda, tA != blas.NoTrans), newOperand(b, ldb, tB != blas.NoTrans)
	// A part has one block of rows, and as many columns as possible, because that is faster. It takes more parts than that if there aren't
	// enough of them for all processors.
	rows, cols := blocks(m), blocks(n)
	parts := min(cols, max((cols+gonumParallel-2)/(gonumParallel-1), (procs+rows-1)/rows))
	// part*cols/parts doesn't fit into 32 bits for very wide matrices
	firstCol := func(part int) int { return (part*(cols/parts) + min(part, cols%parts)) * gonumBlock }
	parallel(procs, rows*parts, 1, func(from, to int) {
		for part := from; part < to; part++ {
			i, j, end, beta := part/parts*gonumBlock, firstCol(part%parts), firstCol(part%parts+1), beta
			for l := 0; l < k; l += gonumBlock {
				gemm(tA, tB, min(gonumBlock, m-i), min(end, n)-j, min(gonumBlock, k-l), alpha,
					a[i*opA.row+l*opA.col:], lda, b[l*opB.row+j*opB.col:], ldb, beta, c[i*ldc+j:], ldc)
				beta = 1
			}
		}
	})
	return true
}
