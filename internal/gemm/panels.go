package gemm

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// This file multiplies matrices of float32 with a loop in assembly. Like in BLIS, both matrices are cut into blocks that fit in the
// caches, which are copied to panels in the order in which that loop (the kernel) reads them.

const (
	mr = 8  // rows of the kernel
	nr = 12 // columns of the kernel

	kc = 256     // length of the panels. A panel of b fits in the L1 cache
	mc = 16 * mr // most rows of a block of a, which fits in the L2 cache
	nc = 256 * nr

	parallelFrom = 1 << 17 // number of multiplications from which on it is worth using several processors
)

// buffers holds *[]float32
var buffers sync.Pool

func buffer(n int) *[]float32 {
	if b, ok := buffers.Get().(*[]float32); ok && cap(*b) >= n {
		*b = (*b)[:n]
		return b
	}
	b := make([]float32, n)
	return &b
}

// panelSource is a matrix in row-major order. Element (i, j) is Data[i*Stride+j], or Data[j*Stride+i] if it's transposed.
type panelSource struct {
	Data   []float32
	Stride int
	Trans  bool
}

// multiplyPanels computes c = alpha·a·b + beta·c, where a is m×k, b is k×n and c is m×n. The slices have to be long enough. c is not transposed.
func multiplyPanels(m, n, k int, alpha float32, a, b panelSource, beta float32, c []float32, ldc int) {
	if m <= 0 || n <= 0 {
		return
	}
	scale(m, n, beta, c, ldc)
	if k <= 0 || alpha == 0 {
		return
	}

	procs := 1
	if m > mr && m*n*k >= parallelFrom {
		procs = runtime.GOMAXPROCS(0)
	}
	// Several blocks for each processor, as they may be of different speeds
	rows := mc
	if procs > 1 {
		rows = min(mc, max(1, m/(4*procs*mr))*mr)
	}

	for jc := 0; jc < n; jc += nc {
		cols := min(nc, n-jc)
		panels := (cols + nr - 1) / nr
		for pc := 0; pc < k; pc += kc {
			depth := min(kc, k-pc)
			packedB := buffer(panels * nr * depth)
			parallel(procs, panels, max(1, panels/(2*procs)), func(from, to int) {
				for p := from; p < to; p++ {
					packB((*packedB)[p*nr*depth:(p+1)*nr*depth], b, pc, jc+p*nr, depth, min(nr, cols-p*nr))
				}
			})
			parallel(procs, m, rows, func(from, to int) {
				packedA := buffer((to - from + mr - 1) / mr * mr * depth)
				block(from, to, cols, depth, alpha, a, pc, *packedA, *packedB, c[jc:], ldc)
				buffers.Put(packedA)
			})
			buffers.Put(packedB)
		}
	}
}

// block multiplies rows [from, to) of a with a packed block of b.
func block(from, to, cols, depth int, alpha float32, a panelSource, pc int, packedA, packedB, c []float32, ldc int) {
	for i := from; i < to; i += mr {
		packA(packedA[(i-from)*depth:][:mr*depth], a, i, pc, min(mr, to-i), depth, alpha)
	}
	var tmp [mr * nr]float32
	for j := 0; j < cols; j += nr {
		pb := &packedB[j*depth]
		w := min(nr, cols-j)
		for i := from; i < to; i += mr {
			pa := &packedA[(i-from)*depth]
			h := min(mr, to-i)
			if h == mr && w == nr {
				_ = c[(i+mr-1)*ldc+j+nr-1]
				kernel(depth, pa, pb, &c[i*ldc+j], ldc)
				continue
			}
			clear(tmp[:])
			kernel(depth, pa, pb, &tmp[0], nr)
			for y := 0; y < h; y++ {
				dst := c[(i+y)*ldc+j:][:w]
				for x := range dst {
					dst[x] += tmp[y*nr+x]
				}
			}
		}
	}
}

func scale(m, n int, beta float32, c []float32, ldc int) {
	if beta == 1 {
		return
	}
	for i := 0; i < m; i++ {
		row := c[i*ldc:][:n]
		if beta == 0 {
			clear(row) // also if there are NaNs
			continue
		}
		for j := range row {
			row[j] *= beta
		}
	}
}

// packA copies h rows of a, starting at (i, p), to a panel in which the elements of a column are next to each other.
func packA(dst []float32, a panelSource, i, p, h, depth int, alpha float32) {
	if h < mr {
		clear(dst)
	}
	if a.Trans {
		for l := 0; l < depth; l++ {
			src, d := a.Data[(p+l)*a.Stride+i:][:h], dst[l*mr:][:h]
			for y, v := range src {
				d[y] = alpha * v
			}
		}
		return
	}
	if h == mr {
		var r [mr][]float32
		for y := range r {
			r[y] = a.Data[(i+y)*a.Stride+p:][:depth]
		}
		r0, r1, r2, r3, r4, r5, r6, r7 := r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]
		for l := range r0 {
			d := (*[mr]float32)(dst[l*mr:])
			d[0], d[1], d[2], d[3] = alpha*r0[l], alpha*r1[l], alpha*r2[l], alpha*r3[l]
			d[4], d[5], d[6], d[7] = alpha*r4[l], alpha*r5[l], alpha*r6[l], alpha*r7[l]
		}
		return
	}
	for y := 0; y < h; y++ {
		for l, v := range a.Data[(i+y)*a.Stride+p:][:depth] {
			dst[l*mr+y] = alpha * v
		}
	}
}

// packB copies w columns of b, starting at (p, j), to a panel in which the elements of a row are next to each other.
func packB(dst []float32, b panelSource, p, j, depth, w int) {
	if w < nr {
		clear(dst)
	}
	if !b.Trans {
		for l := 0; l < depth; l++ {
			src := b.Data[(p+l)*b.Stride+j:]
			if w == nr {
				*(*[nr]float32)(dst[l*nr:]) = *(*[nr]float32)(src)
				continue
			}
			copy(dst[l*nr:], src[:w])
		}
		return
	}
	for x := 0; x < w; x++ {
		for l, v := range b.Data[(j+x)*b.Stride+p:][:depth] {
			dst[l*nr+x] = v
		}
	}
}

// parallel calls fn with ranges of at most size elements that make up [0, n), on the given number of processors.
func parallel(procs, n, size int, fn func(from, to int)) {
	workers := min(procs, (n+size-1)/size)
	var next atomic.Int64
	work := func() {
		for {
			to := int(next.Add(int64(size)))
			if to-size >= n {
				return
			}
			fn(to-size, min(to, n))
		}
	}
	var wg sync.WaitGroup
	for i := 1; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			work()
		}()
	}
	work()
	wg.Wait()
}
