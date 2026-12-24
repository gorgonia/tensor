package tensor

import (
	"github.com/pkg/errors"
)

// This file contains code for the execution engine to stack tensors

func (e StdEng) StackDense(t DenseTensor, axis int, others ...DenseTensor) (retVal DenseTensor, err error) {
	opdims := t.Dims()
	if axis >= opdims+1 {
		err = errors.Errorf(dimMismatch, opdims+1, axis)
		return
	}

	newShape := Shape(BorrowInts(opdims + 1))
	newShape[axis] = len(others) + 1
	shape := t.Shape()
	var cur int
	for i, s := range shape {
		if i == axis {
			cur++
		}
		newShape[cur] = s
		cur++
	}

	allRowMajor, allColMajor, masked := true, t.DataOrder().IsColMajor(), false
	for _, T := range append([]DenseTensor{t}, others...) {
		if !T.Shape().Eq(shape) {
			return nil, errors.Errorf(shapeMismatch, shape, T.Shape())
		}
		if mt, ok := T.(MaskedTensor); ok && mt.IsMasked() {
			masked = true
		}
		allRowMajor = allRowMajor && isRowMajor(T)
		allColMajor = allColMajor && isColMajor(T)
	}
	allNoMat := !masked && (allRowMajor || allColMajor)

	// the result is in row major order, unless all the tensors are in col major order
	var newStrides []int
	var o DataOrder
	if allNoMat && !allRowMajor {
		o = ColMajor
		newStrides = newShape.CalcStridesColMajor()
	} else {
		newStrides = newShape.CalcStrides()
	}
	ap := MakeAP(newShape, newStrides, o, t.Info().Δ)

	retVal = recycledDense(t.Dtype(), ap.Shape(), WithEngine(e))
	retVal.setAP(&ap)

	if newShape.TotalSize() == 0 {
		return retVal, nil // there is nothing to copy
	}
	var mask []bool
	if masked {
		mask = make([]bool, retVal.len())
		retVal.(MaskedTensor).SetMask(mask)
	}

	// every tensor is copied to the part of the result that has its position along the new axis
	partShape := append(append(Shape{}, newShape[:axis]...), newShape[axis+1:]...)
	partStrides := append(append([]int{}, newStrides[:axis]...), newStrides[axis+1:]...)
	partOrder := o
	if !isContiguous(partShape, partStrides, o) {
		partOrder = MakeDataOrder(o, NonContiguous)
	}
	for i, T := range append([]DenseTensor{t}, others...) {
		start := i * newStrides[axis]
		end := start + 1
		for d, size := range partShape {
			end += (size - 1) * partStrides[d]
		}
		part := &Dense{AP: MakeAP(partShape, partStrides, partOrder, t.Info().Δ), e: e, oe: e}
		part.array = retVal.arr().slice(start, end)
		if masked {
			part.mask = mask[start:end]
		}
		if _, err = copyDenseIter(part, T, nil, nil); err != nil {
			return nil, errors.Wrap(err, "Unable to stack")
		}
	}
	return retVal, nil
}
