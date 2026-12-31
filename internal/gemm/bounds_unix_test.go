//go:build linux || darwin

package gemm

import (
	"math"
	"math/rand"
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns a slice of n random floats, next to memory that can't be accessed. That is after the slice if atEnd is true, and
// otherwise before it. Reading or writing it crashes the test.
func guarded(t *testing.T, r *rand.Rand, n int, atEnd bool) []float32 {
	page := syscall.Getpagesize()
	size := (n*4 + page - 1) / page * page
	mem, err := syscall.Mmap(-1, 0, size+2*page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(func() { syscall.Munmap(mem) })
	for _, guard := range [][]byte{mem[:page], mem[page+size:]} {
		if err := syscall.Mprotect(guard, syscall.PROT_NONE); err != nil {
			t.Skip(err)
		}
	}
	start := page
	if atEnd {
		start += size - n*4
	}
	s := unsafe.Slice((*float32)(unsafe.Pointer(&mem[start])), n)
	for i := range s {
		s[i] = float32(r.NormFloat64())
	}
	return s
}

// The kernel only accesses its panels and the elements of the result.
func TestKernelBounds(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, atEnd := range []bool{false, true} {
		for k := 1; k < 40; k++ {
			for _, ldc := range []int{nr, nr + 3} {
				a, b, c := guarded(t, r, k*mr, atEnd), guarded(t, r, k*nr, atEnd), guarded(t, r, (mr-1)*ldc+nr, atEnd)
				before := append([]float32(nil), c...)
				kernel(k, &a[0], &b[0], &c[0], ldc)
				for i, got := range c {
					want := float64(before[i])
					if y, x := i/ldc, i%ldc; x < nr {
						for l := 0; l < k; l++ {
							want += float64(a[l*mr+y]) * float64(b[l*nr+x])
						}
					}
					if !(math.Abs(float64(got)-want) <= 2e-5) {
						t.Fatalf("k = %d, ldc = %d: element %d is %v instead of %v", k, ldc, i, got, want)
					}
				}
			}
		}
	}
}
