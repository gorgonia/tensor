//go:build !amd64 || noasm

package gemm

const (
	mr = 8  // rows of the kernel
	nr = 12 // columns of the kernel
)

// parallelFrom is the number of multiplications from which on it is worth using several processors. That is about half of the best value
// for fast processors like an Apple M5, as slow ones gain more from it.
const parallelFrom = 1 << 19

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

// packRows copies mr rows of the same length to a panel, multiplied by alpha.
func packRows(dst []float32, r *[mr][]float32, alpha float32) {
	r0, r1, r2, r3, r4, r5, r6, r7 := r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]
	for l := range r0 {
		d := (*[mr]float32)(dst[l*mr:])
		d[0], d[1], d[2], d[3] = alpha*r0[l], alpha*r1[l], alpha*r2[l], alpha*r3[l]
		d[4], d[5], d[6], d[7] = alpha*r4[l], alpha*r5[l], alpha*r6[l], alpha*r7[l]
	}
}
