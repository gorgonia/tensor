package tensor

import (
	"github.com/pkg/errors"
	"gonum.org/v1/gonum/blas"
)

// blasMatrix describes how the elements of a matrix are laid out in memory, in terms that BLAS understands.
//
// BLAS works on row major matrices, whose rows can have gaps between them. All other layouts, such as col major matrices
// and transposed ones, are the transpose of a matrix like that.
type blasMatrix struct {
	trans  blas.Transpose
	stride int // the distance between rows, usually called lda
}

// flip returns the layout of the transpose of the matrix.
func (m blasMatrix) flip() blasMatrix {
	if m.trans == blas.NoTrans {
		m.trans = blas.Trans
	} else {
		m.trans = blas.NoTrans
	}
	return m
}

// blasMatrixOf returns the layout of a matrix. ok is false if BLAS does not support it, which happens when there are gaps
// between the elements along both axes.
func blasMatrixOf(t DenseTensor) (retVal blasMatrix, ok bool) {
	shape, strides := t.Shape(), t.Strides()
	if len(shape) != 2 || len(strides) != 2 {
		return retVal, false
	}
	// the stride of an axis with one element is not used, so it can have any value
	fits := func(rows, cols, rowStride, colStride int) (stride int, ok bool) {
		if cols > 1 && colStride != 1 {
			return 0, false
		}
		if rows <= 1 {
			return MaxInt(cols, 1), true
		}
		return rowStride, rowStride >= MaxInt(cols, 1)
	}
	if stride, ok := fits(shape[0], shape[1], strides[0], strides[1]); ok {
		return blasMatrix{blas.NoTrans, stride}, true
	}
	if stride, ok := fits(shape[1], shape[0], strides[1], strides[0]); ok {
		return blasMatrix{blas.Trans, stride}, true
	}
	return retVal, false
}

// blasIncOf returns the distance between the elements of a vector. The vector may have axes with one element.
func blasIncOf(t DenseTensor) (inc int, ok bool) {
	shape, strides := t.Shape(), t.Strides()
	if len(strides) != len(shape) {
		return 0, false
	}
	inc = 1
	var found bool
	for i, dim := range shape {
		if dim == 1 {
			continue
		}
		if found || strides[i] < 1 {
			return 0, false
		}
		inc, found = strides[i], true
	}
	return inc, true
}

// packed returns a copy of t that has no gaps between its elements.
func packed(t DenseTensor) (DenseTensor, error) {
	retVal := recycledDense(t.Dtype(), t.Shape().Clone(), WithEngine(t.Engine()))
	if _, err := copyDenseIter(retVal, t, nil, nil); err != nil {
		return nil, err
	}
	return retVal, nil
}

// blasMatrixOperand returns the layout of a matrix that is only read. If BLAS does not support it, a copy of the matrix
// is returned too, which has to be used instead.
func blasMatrixOperand(t DenseTensor) (DenseTensor, blasMatrix, error) {
	if m, ok := blasMatrixOf(t); ok {
		return t, m, nil
	}
	t, err := packed(t)
	if err != nil {
		return nil, blasMatrix{}, err
	}
	m, ok := blasMatrixOf(t)
	if !ok {
		return nil, m, errors.Errorf("Expected a matrix. Got a tensor of shape %v", t.Shape())
	}
	return t, m, nil
}

// blasVectorOperand is the equivalent of blasMatrixOperand for vectors.
func blasVectorOperand(t DenseTensor) (DenseTensor, int, error) {
	if inc, ok := blasIncOf(t); ok {
		return t, inc, nil
	}
	t, err := packed(t)
	if err != nil {
		return nil, 0, err
	}
	inc, ok := blasIncOf(t)
	if !ok {
		return nil, 0, errors.Errorf("Expected a vector. Got a tensor of shape %v", t.Shape())
	}
	return t, inc, nil
}

// transposedView returns the transpose of a matrix, without changing the matrix or copying its elements.
func transposedView(t DenseTensor) (DenseTensor, error) {
	T, err := assertDense(t)
	if err != nil {
		return nil, err
	}
	retVal := T.ShallowClone()
	retVal.transposeWith = append([]int(nil), T.transposeWith...) // it is returned to a pool when it is not needed any more
	if err = retVal.T(); err != nil {
		return nil, err
	}
	return retVal, nil
}

// cloneWithoutGaps is like Clone, but the clone of a non-contiguous view does not have the gaps that the view has.
func cloneWithoutGaps(t *Dense) (*Dense, error) {
	if t.IsScalar() || t.len() == t.Shape().TotalSize() {
		return t.Clone().(*Dense), nil
	}
	retVal, err := packed(t)
	if err != nil {
		return nil, err
	}
	return assertDense(retVal)
}

// zeroForOuter sets the elements of reuse to 0, because BLAS adds the outer product to them. Operands that share memory
// with reuse are copied first.
func zeroForOuter(reuse *Dense, a **Dense, b Tensor) (Tensor, error) {
	if overlaps(reuse, *a) {
		*a = (*a).Clone().(*Dense)
	}
	if bd, ok := b.(DenseTensor); ok && overlaps(reuse, bd) {
		b = bd.Clone().(Tensor)
	}
	if reuse.len() == reuse.Shape().TotalSize() {
		reuse.Zero()
		return b, nil
	}
	return b, reuse.zeroIter(newFlatIterator(&reuse.AP))
}

// zeroProduct sets the result of multiplying tensors without elements. If the result has elements, then they are sums of
// nothing.
func zeroProduct(prealloc DenseTensor) error {
	d, err := assertDense(prealloc)
	if err != nil {
		return err
	}
	if d.Shape().TotalSize() == 0 {
		return nil
	}
	return d.zeroIter(newFlatIterator(&d.AP))
}
