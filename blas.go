package tensor

import (
	"sync"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/gonum"
	"gorgonia.org/tensor/internal/gemm"
)

var blasdoor sync.Mutex
var whichblas BLAS

// BLAS represents all the possible implementations of BLAS.
// The default is Gonum's Native
type BLAS interface {
	blas.Float32
	blas.Float64
	blas.Complex64
	blas.Complex128
}

// only blastoise.Implementation() and cubone.Implementation() are batchedBLAS -
// they both batch cgo calls (and cubone batches cuda calls)
type batchedBLAS interface {
	WorkAvailable() int
	DoWork()
	BLAS
}

// Use defines which BLAS implementation gorgonia should use.
// The default is Gonum's Native, with a faster product of matrices on ARM64, and of float32 matrices on AMD64. The last digits of its
// results can differ from those of Gonum. Gonum skips zeros, and still calculates small products and all float64 products on AMD64, so
// there a zero times NaN or infinity can be 0. These are the other options:
//		Use(gonum.Implementation{})
//		Use(blastoise.Implementation())
//		Use(cubone.Implementation())
//		Use(cgo.Implementation)
// Note the differences in the brackets. The blastoise and cubone ones are functions.
func Use(b BLAS) {
	// close the blast door! close the blast door!
	blasdoor.Lock()
	// open the blast door! open the blast door!
	defer blasdoor.Unlock()
	// those lines were few of the better additions to the Special Edition. There, I said it. The Special Edition is superior. Except Han still shot first in my mind.

	whichblas = b
}

// LimitBLAS returns a BLAS that does the same as b, with up to n processors at the same time. If b has a lower limit already, it keeps
// that one. If n is not positive, b is returned as it is.
//
// The results are the same, with one exception: if alpha is 0, Gonum still reads the matrices, and the result is NaN if they have a NaN.
// With a limit that can be missing. MatMul always uses an alpha of 1.
//
// It only works for implementations in Go, which are the default one and that of Gonum. Others are returned as they are: libraries like
// OpenBLAS have their own threads, and a setting for them.
func LimitBLAS(b BLAS, n int) BLAS {
	if n <= 0 {
		return b
	}
	if _, ok := b.(gonum.Implementation); ok {
		b = gemm.Gonum{}
	}
	if l, ok := b.(gemm.Limiter); ok {
		return l.Limit(n)
	}
	return b
}

// WhichBLAS returns the BLAS that gorgonia uses.
func WhichBLAS() BLAS { return whichblas }

func init() {
	whichblas = gemm.Default{}
}
