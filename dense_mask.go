package tensor

import "reflect"

// MaskFromSlice makes mask from supplied slice.
//
// The slice is in the order of Data(). For a view with gaps between its elements, the slice can also have one value per
// element of the view, in row major order.
func (t *Dense) MaskFromSlice(x interface{}) {
	t.makeMask()
	size := t.shape.TotalSize()
	if v := reflect.ValueOf(x); size == t.len() || v.Kind() != reflect.Slice || v.Len() != size {
		fillMask(t.mask, x)
		return
	}

	values := make([]bool, size)
	fillMask(values, x)
	it := newFlatIterator(&t.AP)
	for _, v := range values {
		i, err := it.Next()
		if err != nil {
			return
		}
		t.mask[i] = v
	}
}

// orMaskIter masks the elements of dst whose element in src is masked. The iterators walk both in the same order.
func orMaskIter(dst, src []bool, diter, siter Iterator) {
	for {
		i, err := diter.Next()
		if err != nil {
			return
		}
		j, err := siter.Next()
		if err != nil {
			return
		}
		dst[i] = dst[i] || src[j]
	}
}

func sameInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
