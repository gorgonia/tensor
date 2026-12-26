package tensor

// This file contains helpers for operations that only work on tensors whose elements are in row major order, without
// gaps between them.

// isRowMajor returns true if the elements of t are in memory in row major order, without gaps between them.
func isRowMajor(t DenseTensor) bool {
	shape, strides := t.Shape(), t.Strides()
	if t.len() != shape.TotalSize() {
		return false
	}
	if shape.IsScalar() {
		return true
	}
	if len(shape) != len(strides) {
		return false
	}
	expected := 1
	for i := len(shape) - 1; i >= 0; i-- {
		// the stride of an axis with one element is not used, so it can have any value
		if shape[i] != 1 && strides[i] != expected {
			return false
		}
		expected *= shape[i]
	}
	return true
}

// isColMajor returns true if the elements of t are in memory in col major order, without gaps between them.
func isColMajor(t DenseTensor) bool {
	shape, strides := t.Shape(), t.Strides()
	if t.len() != shape.TotalSize() || len(shape) != len(strides) {
		return false
	}
	expected := 1
	for i, dim := range shape {
		if dim != 1 && strides[i] != expected {
			return false
		}
		expected *= dim
	}
	return true
}

// rowMajorMask returns the mask of t, with its elements in row major order. It is nil if t is not masked.
func rowMajorMask(t DenseTensor) []bool {
	mt, ok := t.(MaskedTensor)
	if !ok || !mt.IsMasked() {
		return nil
	}
	mask := mt.Mask()
	if isRowMajor(t) {
		return mask
	}
	retVal := make([]bool, 0, t.Shape().TotalSize())
	it := FlatIteratorFromDense(t)
	for i, err := it.Next(); err == nil; i, err = it.Next() {
		retVal = append(retVal, mask[i])
	}
	return retVal
}

// rowMajorCopy returns a copy of t, with its elements in row major order and without gaps between them. The mask is not
// copied.
func rowMajorCopy(t DenseTensor) (DenseTensor, error) {
	src, err := assertDense(t)
	if err != nil {
		return nil, err
	}
	if src.IsMasked() {
		src = src.ShallowClone()
		src.mask = nil
	}
	retVal := New(Of(t.Dtype()), WithShape(t.Shape().Clone()...), WithEngine(t.Engine()))
	if _, err := copyDenseIter(retVal, src, nil, nil); err != nil {
		return nil, err
	}
	return retVal, nil
}

// rowMajorOperand returns a tensor with the elements of t in row major order. That is t itself if possible. It is a copy
// if t has another layout, or if it shares memory with dest, which the result of the operation is written to.
func rowMajorOperand(t Tensor, dest DenseTensor) (DenseTensor, error) {
	d, err := getDenseTensor(t)
	if err != nil {
		return nil, err
	}
	if isRowMajor(d) && (dest == nil || !overlaps(d, dest)) {
		return d, nil
	}
	return rowMajorCopy(d)
}

// permutedCopy returns a copy of t with its axes in another order, and then with another shape. Its elements are in row major
// order.
func permutedCopy(t *Dense, axes []int, shape Shape) (*Dense, error) {
	ap, _, err := t.AP.T(axes...)
	if err = handleNoOp(err); err != nil {
		return nil, err
	}
	permuted := t.ShallowClone()
	permuted.AP = ap
	permuted.old.zeroOnly()
	retVal, err := rowMajorCopy(permuted)
	if err != nil {
		return nil, err
	}
	if err = retVal.Reshape(shape...); err != nil {
		return nil, err
	}
	return assertDense(retVal)
}

// rowMajorScratch is rowMajorCopy for a copy that is only read during an operation. It is always in memory of the standard
// engine, because other engines may not be able to allocate any.
func rowMajorScratch(t DenseTensor) (DenseTensor, error) {
	td, err := assertDense(t)
	if err != nil {
		return nil, err
	}
	src := &Dense{AP: td.AP, array: td.array, e: StdEng{}, oe: StdEng{}}
	// without what it was before a transpose, only this tells that the elements may be in any order
	src.o = MakeDataOrder(src.o, NonContiguous)
	return rowMajorCopy(src)
}
