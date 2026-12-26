package tensor

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestBorrowInts(t *testing.T) {
	for size := 0; size <= maxDims+2; size++ {
		for i := 0; i < 5; i++ {
			a, b := BorrowInts(size), BorrowInts(size)
			assert.Equal(t, make([]int, size), a)
			assert.Equal(t, size, cap(a))
			for j := range a {
				a[j], b[j] = 1, 2
			}
			for j := range a {
				assert.Equal(t, 1, a[j], "two borrowed slices share memory")
			}
			ReturnInts(a[:size/2]) // all of it is returned
			ReturnInts(b)
		}
	}
	ReturnInts(nil)

	assert.Zero(t, testing.AllocsPerRun(100, func() { ReturnInts(BorrowInts(3)) }))
}
