package storage

import (
	"reflect"
	"testing"
)

func TestCopier(t *testing.T) {
	type numbers struct{ a, b, c float32 }
	type pointers struct {
		name string
		n    *int
	}
	x := new(int)
	for _, tc := range []struct {
		src, dst, want interface{}
		pointers       bool
	}{
		{[]float32{1, 2, 3}, make([]float32, 3), []float32{0, 2, 3}, false},
		{[]numbers{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, make([]numbers, 3), []numbers{{}, {4, 5, 6}, {7, 8, 9}}, false},
		{[]string{"a", "b", "c"}, make([]string, 3), []string{"", "b", "c"}, true},
		{[]pointers{{"a", nil}, {"b", x}, {"c", nil}}, make([]pointers, 3), []pointers{{}, {"b", x}, {"c", nil}}, true},
	} {
		typ := reflect.TypeOf(tc.src).Elem()
		size := int(typ.Size())
		copier := NewCopier(typ)
		if copier.hasPointers != tc.pointers {
			t.Errorf("%v: want hasPointers to be %v", typ, tc.pointers)
		}
		// all elements but the first are copied to the same position
		copied := copier.Copy(AsByteSlice(tc.dst)[size:], AsByteSlice(tc.src)[size:])
		if copied != 2*size {
			t.Errorf("%v: want %d copied bytes, got %d", typ, 2*size, copied)
		}
		if !reflect.DeepEqual(tc.dst, tc.want) {
			t.Errorf("%v: want %v, got %v", typ, tc.want, tc.dst)
		}
	}
}
