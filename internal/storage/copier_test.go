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
		plainData      bool
	}{
		{[]float32{1, 2, 3}, make([]float32, 3), []float32{0, 2, 3}, true},
		{[]numbers{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, make([]numbers, 3), []numbers{{}, {4, 5, 6}, {7, 8, 9}}, true},
		{[]string{"a", "b", "c"}, make([]string, 3), []string{"", "b", "c"}, false},
		{[]pointers{{"a", nil}, {"b", x}, {"c", nil}}, make([]pointers, 3), []pointers{{}, {"b", x}, {"c", nil}}, false},
	} {
		typ := reflect.TypeOf(tc.src).Elem()
		size := int(typ.Size())
		copier := NewCopier(typ)
		if copier.plainData != tc.plainData {
			t.Errorf("%v: want plainData to be %v", typ, tc.plainData)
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

// Only as many values as there are in the source are copied, and the rest of the destination does not change.
func TestCopier_shorterSource(t *testing.T) {
	numbers := []int16{1, 2, 3}
	if n := NewCopier(reflect.TypeOf(int16(0))).Copy(AsByteSlice(numbers), AsByteSlice([]int16{7, 8})); n != 4 {
		t.Errorf("want 4 copied bytes, got %d", n)
	}
	if want := []int16{7, 8, 3}; !reflect.DeepEqual(numbers, want) {
		t.Errorf("want %v, got %v", want, numbers)
	}

	strs := []string{"a", "b", "c"}
	typ := reflect.TypeOf("")
	if n := NewCopier(typ).Copy(AsByteSlice(strs), AsByteSlice([]string{"x", "y"})); n != 2*int(typ.Size()) {
		t.Errorf("want %d copied bytes, got %d", 2*typ.Size(), n)
	}
	if want := []string{"x", "y", "c"}; !reflect.DeepEqual(strs, want) {
		t.Errorf("want %v, got %v", want, strs)
	}
}

func TestCopier_zeroValue(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("want a panic, because the type is not known")
		}
	}()
	var c Copier
	c.Copy(make([]byte, 8), make([]byte, 8))
}
