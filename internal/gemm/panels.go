package gemm

import (
	"sync"
	"sync/atomic"
)

// This file multiplies matrices of float32 with a loop in assembly. Like in BLIS, both matrices are cut into blocks that fit in the
// caches, which are copied to panels in the order in which that loop (the kernel) reads them.

const (
	kc = 256     // length of the panels. A panel of b fits in the L1 cache
	mc = 16 * mr // most rows of a block of a, which fits in the L2 cache
	nc = 256 * nr
)

// maxShared is how many elements are packed at a time for all processors to share, and maxRows is how many rows of a multiplyColumns
// packs at a time, which is a multiple of mr. Only tests change them.
var (
	maxShared = 1 << 20
	maxRows   = 256 * mr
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

// from returns the matrix without its first rows.
func (s panelSource) from(row int) panelSource {
	if s.Trans {
		s.Data = s.Data[row:]
	} else {
		s.Data = s.Data[row*s.Stride:]
	}
	return s
}

// multiplyPanels computes c = alpha·a·b + beta·c with up to maxProcs goroutines, where a is m×k, b is k×n and c is m×n. The slices have to be long enough. c is not transposed.
func multiplyPanels(maxProcs, m, n, k int, alpha float32, a, b panelSource, beta float32, c []float32, ldc int) {
	if m <= 0 || n <= 0 {
		return
	}
	scale(m, n, beta, c, ldc)
	if k <= 0 || alpha == 0 {
		return
	}
	tiles, panels := (m+mr-1)/mr, (n+nr-1)/nr
	procs := 1
	if tiles*mr*panels*nr*k >= parallelFrom { // the kernel always calculates mr×nr elements
		procs = maxProcs
	}
	// Both ways are equally fast for square matrices
	multiply, parts := multiplyRows, tiles
	if n >= 2*m && panels >= min(procs, tiles) {
		multiply, parts = multiplyColumns, panels
	}
	if parts == 1 {
		procs = 1
	}
	multiply(procs, m, n, k, alpha, a, b, c, ldc)
}

// sharedDepth returns how much of k is done at a time, for which size×k elements are packed for all processors to share. The more that is,
// the fewer times they have to wait for each other.
func sharedDepth(procs, size int) int {
	if procs == 1 {
		return kc
	}
	return max(1, maxShared/(size*kc)) * kc
}

// multiplyRows adds alpha·a·b to c. The processors share the panels of b, and each one multiplies some of the rows of a with them.
func multiplyRows(procs, m, n, k int, alpha float32, a, b panelSource, c []float32, ldc int) {
	// Several blocks for each processor, as they may be of different speeds
	rows := mc
	if procs > 1 {
		rows = min(mc, max(1, m/(4*procs*mr))*mr)
	}
	for jc := 0; jc < n; jc += nc {
		cols := min(nc, n-jc)
		panels := (cols + nr - 1) / nr
		shared := sharedDepth(procs, panels*nr)
		for start := 0; start < k; start += shared {
			end := min(start+shared, k)
			packedB := buffer(panels * nr * (end - start))
			blocks := (end - start + kc - 1) / kc
			parallel(procs, panels*blocks, max(1, panels*blocks/(2*procs)), func(from, to int) {
				for i := from; i < to; i++ {
					p, pc := i%panels, start+i/panels*kc
					depth := min(kc, end-pc)
					packB((*packedB)[(pc-start)*panels*nr+p*nr*depth:][:nr*depth], b, pc, jc+p*nr, depth, min(nr, cols-p*nr))
				}
			})
			parallel(procs, m, rows, func(from, to int) {
				packedA := buffer((to - from + mr - 1) / mr * mr * min(kc, end-start))
				for pc := start; pc < end; pc += kc {
					depth := min(kc, end-pc)
					for i := from; i < to; i += mr {
						packA((*packedA)[(i-from)*depth:][:mr*depth], a, i, pc, min(mr, to-i), depth, alpha)
					}
					block(from, to, cols, depth, *packedA, (*packedB)[(pc-start)*panels*nr:], c[jc:], ldc)
				}
				buffers.Put(packedA)
			})
			buffers.Put(packedB)
		}
	}
}

// multiplyColumns adds alpha·a·b to c. The processors share the panels of a, and each one multiplies them with some of the columns of b.
// If there are few rows, that is faster than multiplyRows: the panels of b stay in the cache of a processor until they were multiplied with
// all of the rows, instead of being read again by each processor for a few rows.
func multiplyColumns(procs, m, n, k int, alpha float32, a, b panelSource, c []float32, ldc int) {
	for ; m > maxRows; m -= maxRows {
		multiplyColumns(procs, maxRows, n, k, alpha, a, b, c, ldc)
		a, c = a.from(maxRows), c[maxRows*ldc:]
	}
	tiles, panels := (m+mr-1)/mr, (n+nr-1)/nr
	size := 16
	if procs > 1 {
		size = min(16, max(1, panels/(4*procs)))
	}
	shared := sharedDepth(procs, tiles*mr)
	for start := 0; start < k; start += shared {
		end := min(start+shared, k)
		packedA := buffer(tiles * mr * (end - start))
		blocks := (end - start + kc - 1) / kc
		parallel(procs, tiles*blocks, max(1<<14/(mr*kc)+1, tiles*blocks/(2*procs)), func(from, to int) {
			for i := from; i < to; i++ {
				t, pc := i%tiles, start+i/tiles*kc
				depth := min(kc, end-pc)
				packA((*packedA)[(pc-start)*tiles*mr+t*mr*depth:][:mr*depth], a, t*mr, pc, min(mr, m-t*mr), depth, alpha)
			}
		})
		parallel(procs, panels, size, func(from, to int) {
			packedB := buffer((to - from) * nr * min(kc, end-start))
			cols := min(to*nr, n) - from*nr
			for pc := start; pc < end; pc += kc {
				depth := min(kc, end-pc)
				for p := from; p < to; p++ {
					packB((*packedB)[(p-from)*nr*depth:][:nr*depth], b, pc, p*nr, depth, min(nr, n-p*nr))
				}
				for i := 0; i < m; i += mc {
					block(i, min(i+mc, m), cols, depth, (*packedA)[(pc-start)*tiles*mr+i*depth:], *packedB, c[from*nr:], ldc)
				}
			}
			buffers.Put(packedB)
		})
		buffers.Put(packedA)
	}
}

// block adds the product of the packed rows [from, to) of a and a packed block of b to c.
func block(from, to, cols, depth int, packedA, packedB, c []float32, ldc int) {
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
		packRows(dst, &r, alpha)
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
