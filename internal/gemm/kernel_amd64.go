//go:build amd64 && !noasm

package gemm

import "golang.org/x/sys/cpu"

const (
	mr = 6  // rows of the kernel
	nr = 16 // columns of the kernel
)

// hasKernel is true if there is a kernel in assembly.
const hasKernel = true

var (
	useAVX2 bool

	// parallelFrom is the number of multiplications from which on it is worth using several processors.
	parallelFrom int
)

func init() { setAVX2(cpu.X86.HasAVX2 && cpu.X86.HasFMA) }

func setAVX2(use bool) {
	useAVX2, parallelFrom = use, 1<<18
	if use {
		parallelFrom = 1 << 20
	}
}

// kernel adds the product of a panel of a (6×k, by columns) and a panel of b (k×16, by rows) to c, of which the rows are ldc elements apart.
// k can't be 0.
func kernel(k int, a, b, c *float32, ldc int) {
	if useAVX2 {
		kernelAVX2(k, a, b, c, ldc)
		return
	}
	kernelSSE2(k, a, b, c, ldc)
}

//go:noescape
func kernelAVX2(k int, a, b, c *float32, ldc int)

//go:noescape
func kernelSSE2(k int, a, b, c *float32, ldc int)

// usePanels returns whether the kernel is faster than Gonum, although the matrices have to be copied for it. The limits were measured
// on an Intel Core i7-1165G7 and a Core Ultra 7 270K Plus with AVX2, and on a Celeron J3455, which only has SSE.
func usePanels(transB bool, m, n, k int) bool {
	if m < 4 || n < 1 || k < 1 || m*n*k < 2048 {
		return false
	}
	if transB {
		// Gonum is fast if the rows of b are next to each other
		if useAVX2 {
			return m >= 2*mr && n >= nr
		}
		return m >= 4*mr && n >= 2*nr || m >= 16*mr && n >= nr
	}
	if m*k <= 32 && n >= 32 && n <= 192 {
		// Gonum adds a multiple of a row of b to c for each element of a. For a few long rows that is faster than what it takes to copy
		// the matrices. If there are more columns, Gonum starts goroutines.
		return false
	}
	return true
}

// packRows copies mr rows of the same length to a panel, multiplied by alpha.
func packRows(dst []float32, r *[mr][]float32, alpha float32) {
	r0 := r[0]
	r1, r2, r3, r4, r5 := r[1][:len(r0)], r[2][:len(r0)], r[3][:len(r0)], r[4][:len(r0)], r[5][:len(r0)]
	for l := range r0 {
		d := (*[mr]float32)(dst[l*mr:])
		d[0], d[1], d[2] = alpha*r0[l], alpha*r1[l], alpha*r2[l]
		d[3], d[4], d[5] = alpha*r3[l], alpha*r4[l], alpha*r5[l]
	}
}
