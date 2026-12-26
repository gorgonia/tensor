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

func isMasked(t Tensor) bool {
	mt, ok := t.(MaskedTensor)
	return ok && mt.IsMasked()
}

// combinedMask returns a mask in row major order with the elements that are masked in any of the operands. It is nil if none
// of them has a mask.
func combinedMask(operands ...Tensor) []bool {
	var mask []bool
	for _, t := range operands {
		d, ok := t.(DenseTensor)
		if !ok || !isMasked(t) {
			continue
		}
		operandMask := rowMajorMask(d)
		if mask == nil {
			mask = append(make([]bool, 0, len(operandMask)), operandMask...)
			continue
		}
		for i, masked := range operandMask {
			mask[i] = mask[i] || masked
		}
	}
	return mask
}

// clearMask unmasks the elements of a tensor that the result of an operation without masks was written to.
func clearMask(t Tensor) {
	if isMasked(t) {
		setRowMajorMask(t, nil)
	}
}

// maskResult prepares the mask of the result of an elementwise operation. It returns a function to call with the result, or
// nil if no masks are involved.
//
// Like in NumPy, an element of the result is masked if it is masked in any of the operands. A reuse tensor gets the mask of
// the result. An increment tensor keeps its own mask, and masked elements are not added to it.
func maskResult(reuse DenseTensor, incr bool, operands ...Tensor) func(result Tensor, err error) {
	if incr {
		// tensors with one element are not iterated on, so a masked element is added too, and has to be restored
		if reuse == nil || reuse.Shape().TotalSize() != 1 {
			return nil
		}
		if mask := combinedMask(append(operands, reuse)...); mask == nil || !mask[0] {
			return nil
		}
		before := reuse.arrPtr().Get(0)
		return func(Tensor, error) { reuse.Set(0, before) }
	}
	mask := combinedMask(operands...)

	// operations skip the masked elements of the reuse tensor, so it needs the mask of the result before the operation
	if reuse != nil && isMasked(reuse) {
		setRowMajorMask(reuse, mask)
		return nil
	}
	if mask == nil {
		return nil
	}
	return func(result Tensor, err error) {
		if err == nil {
			setRowMajorMask(result, mask)
		}
	}
}

// maskWithScalar returns t with all of its elements masked if s is a masked scalar tensor. Otherwise it returns t. The mask
// of t itself only changes if the operation is unsafe, because then t is also the result.
func maskWithScalar(t Tensor, s interface{}, unsafe bool) Tensor {
	scalar, ok := s.(DenseTensor)
	if !ok || !isMasked(scalar) || !rowMajorMask(scalar)[0] {
		return t
	}
	d, ok := t.(*Dense)
	if !ok {
		return t
	}
	if !unsafe {
		d = d.ShallowClone()
	}
	d.mask = make([]bool, d.len())
	for i := range d.mask {
		d.mask[i] = true
	}
	return d
}

// setRowMajorMask replaces the mask of t with one that is in row major order. If mask is nil, no elements are masked.
func setRowMajorMask(t Tensor, mask []bool) {
	d, ok := t.(*Dense)
	if !ok {
		return
	}
	if !d.IsMasked() {
		d.mask = make([]bool, d.len())
	}
	it := newFlatIterator(&d.AP)
	for row := 0; row < d.shape.TotalSize(); row++ {
		i, err := it.Next()
		if err != nil {
			return
		}
		d.mask[i] = mask != nil && mask[row]
	}
}

// unmaskedDivisionErr drops the error of an integer division if all zeros that it was divided by are masked. The loops do not
// always know the masks of both operands. A divisor of nil is a scalar zero.
func unmaskedDivisionErr(err error, divisor Tensor, operands ...Tensor) error {
	if _, ok := err.(interface{ Indices() []int }); !ok {
		return err
	}
	mask := combinedMask(operands...)
	if mask == nil {
		return err
	}
	if divisor == nil {
		for _, masked := range mask {
			if !masked {
				return err
			}
		}
		return nil
	}
	d, ok := divisor.(*Dense)
	if !ok {
		return err
	}
	it := newFlatIterator(&d.AP)
	for _, masked := range mask {
		i, itErr := it.Next()
		if itErr != nil {
			return err
		}
		if !masked && reflect.ValueOf(d.Get(i)).IsZero() {
			return err
		}
	}
	return nil
}
