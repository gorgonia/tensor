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
