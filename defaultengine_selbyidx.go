package tensor

import (
	"github.com/pkg/errors"
	"gorgonia.org/tensor/internal/storage"
)

// SelectByIndices selects the values given the in `indices` tensor.
func (e StdEng) SelectByIndices(a, indices Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	if err = checkSelectByIndices(a, indices, axis); err != nil {
		return nil, err
	}

	expectedShape := a.Shape().Clone()
	expectedShape[axis] = indices.Shape().TotalSize()

	// the operands have to be read before the options are handled, because that can change the layout of the reuse tensor
	dest, _ := resultMemory(a, opts...)
	idx, err := selectedIndices(indices, dest, axis, a.Shape()[axis])
	if err != nil {
		return nil, err
	}
	src, err := rowMajorOperand(a, dest)
	if err != nil {
		return nil, errors.Wrapf(err, opFail, "SelectByIndices")
	}

	order := a.DataOrder()
	if dest != nil {
		order = dest.DataOrder()
	}
	reuse, safe, toReuse, _, _, err := handleFuncOpts(expectedShape, a.Dtype(), order, true, opts...)
	if err != nil {
		return nil, errors.Wrap(err, "Unable to handle funcOpts")
	}
	switch {
	case toReuse:
	case safe:
		reuse = New(WithShape(expectedShape...), Of(a.Dtype()))
	default:
		if a.Shape()[axis] != expectedShape[axis] {
			return nil, errors.Errorf("An unsafe operation needs one index for each of the %d elements of axis %d. Got %d", a.Shape()[axis], axis, expectedShape[axis])
		}
		if reuse, err = getDenseTensor(a); err != nil {
			return nil, errors.Wrapf(err, opFail, "SelectByIndices")
		}
	}

	result := reuse
	if !isRowMajor(reuse) {
		result = New(WithShape(expectedShape...), Of(a.Dtype()))
	}
	e.selectByIdx(axis, idx, src, result)
	if result != reuse {
		if _, err = copyDenseIter(reuse, result, nil, nil); err != nil {
			return nil, errors.Wrapf(err, opFail, "SelectByIndices")
		}
	}
	return reuse, nil
}

// checkSelectByIndices checks the operands of SelectByIndices and SelectByIndicesB.
func checkSelectByIndices(a, indices Tensor, axis int) error {
	for _, t := range []Tensor{a, indices} {
		if mt, ok := t.(MaskedTensor); ok && mt.IsMasked() {
			return errors.New("Selecting by indices is not yet implemented for masked tensors")
		}
	}
	if !indices.Shape().IsVectorLike() {
		return errors.Errorf("Expected indices to be a vector. Got %v instead", indices.Shape())
	}
	if indices.Dtype() != Int {
		return errors.Errorf("Expected indices to be a vector of ints. Got %v instead", indices.Dtype())
	}
	if axis < 0 || axis >= a.Dims() {
		return errors.Errorf("Cannot select by indices on axis %d. Input only has %d dims", axis, a.Dims())
	}
	return nil
}

// selectedIndices returns the elements of indices, which have to be valid for an axis of the given size.
func selectedIndices(indices Tensor, dest DenseTensor, axis, size int) ([]int, error) {
	d, err := rowMajorOperand(indices, dest)
	if err != nil {
		return nil, err
	}
	retVal := getInts(d)
	for _, idx := range retVal {
		if idx < 0 || idx >= size {
			return nil, errors.Errorf(indexOOBAxis, idx, axis, size)
		}
	}
	return retVal, nil
}

// selectByIdx copies the selected parts of a to retVal. Both have to be in row major order.
func (e StdEng) selectByIdx(axis int, indices []int, a, retVal DenseTensor) {
	shape := a.Shape()
	outer, inner := ProdInts(shape[:axis]), ProdInts(shape[axis+1:])
	typ, src, dst := a.rtype(), a.hdr(), retVal.hdr()

	var dstStart int
	size := int(typ.Size())
	copier := storage.NewCopier(typ)
	for o := 0; o < outer; o++ {
		start := o * shape[axis] * inner
		for _, idx := range indices {
			srcStart := start + idx*inner
			copier.Copy(dst.Raw[dstStart*size:(dstStart+inner)*size], src.Raw[srcStart*size:(srcStart+inner)*size])
			dstStart += inner
		}
	}
}

// SelectByIndicesB computes the gradient of the result of `SelectByIndices`. If a reuse tensor is passed in, the gradient
// is added to it.
func (e StdEng) SelectByIndicesB(input, outGrad, indices Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	if err = checkSelectByIndices(input, indices, axis); err != nil {
		return nil, err
	}
	if mt, ok := outGrad.(MaskedTensor); ok && mt.IsMasked() {
		return nil, errors.New("Selecting by indices is not yet implemented for masked tensors")
	}
	if input.Dtype() != outGrad.Dtype() {
		return nil, errors.Errorf(dtypeMismatch, input.Dtype(), outGrad.Dtype())
	}
	gradShape := input.Shape().Clone()
	gradShape[axis] = indices.Shape().TotalSize()
	bothVectors := outGrad.Shape().IsVectorLike() && gradShape.IsVectorLike()
	if outGrad.Shape().TotalSize() != gradShape.TotalSize() || !bothVectors && !outGrad.Shape().Eq(gradShape) {
		return nil, errors.Errorf(shapeMismatch, gradShape, outGrad.Shape())
	}

	fo := ParseFuncOpts(opts...)
	reuseT, _ := fo.IncrReuse()
	returnOpOpt(fo)
	var dest DenseTensor
	order := input.DataOrder()
	if reuseT != nil {
		if dest, err = getDenseTensor(reuseT); err != nil {
			return nil, errors.Wrapf(err, opFail, "SelectByIndicesB")
		}
		order = dest.DataOrder()
	}
	idx, err := selectedIndices(indices, dest, axis, input.Shape()[axis])
	if err != nil {
		return nil, err
	}
	src, err := rowMajorOperand(outGrad, dest)
	if err != nil {
		return nil, errors.Wrapf(err, opFail, "SelectByIndicesB")
	}

	reuse, _, toReuse, _, _, err := handleFuncOpts(input.Shape(), input.Dtype(), order, true, opts...)
	if err != nil {
		return nil, errors.Wrap(err, "Unable to handle funcOpts")
	}
	if !toReuse {
		reuse = New(WithShape(input.Shape().Clone()...), Of(input.Dtype()))
	}

	result := reuse
	if !isRowMajor(reuse) {
		if result, err = rowMajorCopy(reuse); err != nil {
			return nil, errors.Wrapf(err, opFail, "SelectByIndicesB")
		}
	}
	if err = e.selectByIndicesB(axis, idx, src, result); err != nil {
		return nil, errors.Wrapf(err, opFail, "SelectByIndicesB")
	}
	if result != reuse {
		if _, err = copyDenseIter(reuse, result, nil, nil); err != nil {
			return nil, errors.Wrapf(err, opFail, "SelectByIndicesB")
		}
	}
	return reuse, nil
}

// selectByIndicesB adds the parts of outGrad to the parts of retVal that they were selected from. Both have to be in row
// major order.
func (e StdEng) selectByIndicesB(axis int, indices []int, outGrad, retVal DenseTensor) error {
	shape := retVal.Shape()
	outer, inner := ProdInts(shape[:axis]), ProdInts(shape[axis+1:])
	typ, src, dst := retVal.rtype(), outGrad.hdr(), retVal.hdr()

	var srcStart int
	for o := 0; o < outer; o++ {
		start := o * shape[axis] * inner
		for _, idx := range indices {
			dstStart := start + idx*inner
			if err := e.E.AddSliced(typ, dst, dstStart, dstStart+inner, src, srcStart, srcStart+inner); err != nil {
				return err
			}
			srcStart += inner
		}
	}
	return nil
}
