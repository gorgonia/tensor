package gemm

import (
	"runtime"
	"sync"
	"sync/atomic"
)

const (
	unit     = 4   // the number of rows and columns that are multiplied together
	maxDepth = 256 // the size of the shared dimension that is multiplied at once
	maxCols  = 512 // the number of columns that are multiplied at once
	split    = 64  // the number of rows or columns that a goroutine multiplies at once

	minParallel = 48 * 48 * 48 // the number of products from which it is worth using more than one goroutine
)

// operand is a matrix in which the element (i, j) is data[i*row+j*col].
type operand[T float32 | float64] struct {
	data     []T
	row, col int
}

func newOperand[T float32 | float64](data []T, stride int, transposed bool) operand[T] {
	if transposed {
		return operand[T]{data, 1, stride}
	}
	return operand[T]{data, stride, 1}
}

// multiply calculates c = a * b, where a is (m, k) and b is (k, n). c is in row major order. None of the sizes can be 0.
func multiply[T float32 | float64](m, n, k int, a, b operand[T], c []T, stride int) {
	workers := runtime.GOMAXPROCS(0)
	size := max(m, n)
	pieces := (size + split - 1) / split
	if workers = min(workers, pieces); workers == 1 || m*n*k < minParallel {
		serial(m, n, k, a, b, c, stride)
		return
	}

	// every goroutine calculates some of the rows or columns of c
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			for {
				start := (int(next.Add(1)) - 1) * split
				if start >= size {
					return
				}
				count := min(split, size-start)
				if m >= n {
					part := operand[T]{a.data[start*a.row:], a.row, a.col}
					serial(count, n, k, part, b, c[start*stride:], stride)
				} else {
					part := operand[T]{b.data[start*b.col:], b.row, b.col}
					serial(m, count, k, a, part, c[start:], stride)
				}
			}
		}()
	}
	wg.Wait()
}

func serial[T float32 | float64](m, n, k int, a, b operand[T], c []T, stride int) {
	for i := 0; i < m; i++ {
		clear(c[i*stride : i*stride+n])
	}

	// the elements are copied to the order in which addBlock reads them
	depth := min(k, maxDepth)
	cols := (min(n, maxCols) + unit - 1) / unit * unit
	pool := poolOf[T]()
	buf := borrow[T](pool, depth*(cols+unit))
	defer pool.Put(buf)
	rowsA, colsB := (*buf)[:depth*unit], (*buf)[depth*unit:]

	for l := 0; l < k; l += maxDepth {
		depth := min(maxDepth, k-l)
		for j := 0; j < n; j += maxCols {
			cols := min(maxCols, n-j)
			for u := 0; u < cols; u += unit {
				pack(colsB[u*depth:(u+unit)*depth], b.data[l*b.row+(j+u)*b.col:], b.row, b.col, min(unit, cols-u))
			}
			for i := 0; i < m; i += unit {
				rows := min(unit, m-i)
				pack(rowsA[:unit*depth], a.data[i*a.row+l*a.col:], a.col, a.row, rows)
				for u := 0; u < cols; u += unit {
					block := colsB[u*depth : (u+unit)*depth]
					if width := min(unit, cols-u); rows < unit || width < unit {
						// some elements of the block are outside of c
						var tmp [unit * unit]T
						addBlock(rowsA[:unit*depth], block, tmp[:], unit)
						for r := 0; r < rows; r++ {
							for w := 0; w < width; w++ {
								c[(i+r)*stride+j+u+w] += tmp[r*unit+w]
							}
						}
						continue
					}
					addBlock(rowsA[:unit*depth], block, c[i*stride+j+u:], stride)
				}
			}
		}
	}
}

var float32s, float64s sync.Pool // pointers to slices

func poolOf[T float32 | float64]() *sync.Pool {
	var x T
	if _, ok := any(x).(float32); ok {
		return &float32s
	}
	return &float64s
}

// borrow returns a slice with n elements, which can have any value.
func borrow[T float32 | float64](pool *sync.Pool, n int) *[]T {
	if buf, ok := pool.Get().(*[]T); ok && cap(*buf) >= n {
		*buf = (*buf)[:n]
		return buf
	}
	buf := make([]T, n)
	return &buf
}

// pack copies up to unit rows or columns to dst. The elements at the same position of each are next to each other,
// and the ones after the last row or column are zeros. along is the distance between the elements of a row or column, and
// across the distance between the rows or columns.
func pack[T float32 | float64](dst, src []T, along, across, count int) {
	if count < unit {
		clear(dst)
		for p := 0; p*unit < len(dst); p++ {
			for u := 0; u < count; u++ {
				dst[p*unit+u] = src[p*along+u*across]
			}
		}
		return
	}
	if across == 1 {
		for p := 0; p*unit < len(dst); p++ {
			*(*[unit]T)(dst[p*unit:]) = *(*[unit]T)(src[p*along:])
		}
		return
	}
	s0, s1, s2, s3 := src, src[across:], src[2*across:], src[3*across:]
	for p := 0; p*unit < len(dst); p++ {
		d := (*[unit]T)(dst[p*unit:])
		d[0], d[1], d[2], d[3] = s0[p*along], s1[p*along], s2[p*along], s3[p*along]
	}
}

// addBlock adds the product of 4 rows and 4 columns to c.
func addBlock[T float32 | float64](a, b, c []T, stride int) {
	var c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33 T
	for len(a) >= 4 && len(b) >= 4 {
		a0, a1, a2, a3 := a[0], a[1], a[2], a[3]
		b0, b1, b2, b3 := b[0], b[1], b[2], b[3]
		c00 += a0 * b0
		c01 += a0 * b1
		c02 += a0 * b2
		c03 += a0 * b3
		c10 += a1 * b0
		c11 += a1 * b1
		c12 += a1 * b2
		c13 += a1 * b3
		c20 += a2 * b0
		c21 += a2 * b1
		c22 += a2 * b2
		c23 += a2 * b3
		c30 += a3 * b0
		c31 += a3 * b1
		c32 += a3 * b2
		c33 += a3 * b3
		a, b = a[4:], b[4:]
	}
	row := (*[4]T)(c)
	row[0], row[1], row[2], row[3] = row[0]+c00, row[1]+c01, row[2]+c02, row[3]+c03
	row = (*[4]T)(c[stride:])
	row[0], row[1], row[2], row[3] = row[0]+c10, row[1]+c11, row[2]+c12, row[3]+c13
	row = (*[4]T)(c[2*stride:])
	row[0], row[1], row[2], row[3] = row[0]+c20, row[1]+c21, row[2]+c22, row[3]+c23
	row = (*[4]T)(c[3*stride:])
	row[0], row[1], row[2], row[3] = row[0]+c30, row[1]+c31, row[2]+c32, row[3]+c33
}
