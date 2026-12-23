package tensor

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
)

// The memory of scalars is reused for scalars of any type with the same size. Memory that the garbage collector scans for
// pointers must not be, because it would take a number for a pointer.
func TestScalarToHeader_pointers(t *testing.T) {
	type pair struct{ a, b *int }
	x := 1
	for _, tc := range []struct{ withPointers, sameSize interface{} }{
		{"x", [unsafe.Sizeof("")]byte{1}},
		{&x, uintptr(1)},
		{unsafe.Pointer(&x), uintptr(1)},
		{pair{&x, &x}, [unsafe.Sizeof(pair{})]byte{1}},
	} {
		used := make(map[*byte]bool)
		var keep [][]byte // otherwise the addresses could be used again
		for i := 0; i < 100; i++ {
			hdr, newAlloc := scalarToHeader(tc.withPointers)
			used[&hdr.Raw[0]] = true
			keep = append(keep, hdr.Raw)
			if newAlloc {
				freeScalar(hdr.Raw)
			}

			hdr, _ = scalarToHeader(tc.sameSize)
			if used[&hdr.Raw[0]] {
				t.Fatalf("the memory of a %T was used for a %T", tc.withPointers, tc.sameSize)
			}
			keep = append(keep, hdr.Raw)
		}
	}

	// numbers still use the pool
	hdr, newAlloc := scalarToHeader(1.0)
	assert.True(t, newAlloc)
	freeScalar(hdr.Raw)
}

func TestScalarStrings(t *testing.T) {
	a := New(WithBacking([]string{"a", "b", "c"}))
	b := New(WithBacking([]complex128{1, 2, 3}))
	for i := 0; i < 100; i++ {
		eq, err := ElEq(a, "b")
		if err != nil {
			t.Fatal(err)
		}
		assert.Equal(t, []bool{false, true, false}, eq.Data())
		sum, err := Add(b, complex(1, 1))
		if err != nil {
			t.Fatal(err)
		}
		assert.Equal(t, []complex128{2 + 1i, 3 + 1i, 4 + 1i}, sum.Data())
	}
}
