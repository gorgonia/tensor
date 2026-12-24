package tensor

import (
	"reflect"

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

	if inner == 1 && selectElements(typ, dst, src, indices, outer, shape[axis]) {
		return
	}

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

	if inner == 1 && addSelectedElements(typ, dst, src, indices, outer, shape[axis]) {
		return nil
	}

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

// selectElements selects single elements of each of the rows of src, which have the given size. It returns false if there
// is no loop for the type.
func selectElements(typ reflect.Type, dst, src *storage.Header, indices []int, rows, size int) bool {
	if typ == String.Type {
		selectFromRows(dst.Strings(), src.Strings(), indices, rows, size)
		return true
	}
	if storage.HasPointers(typ) {
		return false // the garbage collector has to know about copied pointers
	}
	switch typ.Size() {
	case 1:
		selectFromRows(dst.Uint8s(), src.Uint8s(), indices, rows, size)
	case 2:
		selectFromRows(dst.Uint16s(), src.Uint16s(), indices, rows, size)
	case 4:
		selectFromRows(dst.Uint32s(), src.Uint32s(), indices, rows, size)
	case 8:
		selectFromRows(dst.Uint64s(), src.Uint64s(), indices, rows, size)
	case 16:
		selectFromRows(dst.Complex128s(), src.Complex128s(), indices, rows, size)
	default:
		return false
	}
	return true
}

func selectFromRows[T any](dst, src []T, indices []int, rows, size int) {
	n := len(indices)
	for r := 0; r < rows; r++ {
		to, from := dst[r*n:(r+1)*n], src[r*size:(r+1)*size]
		for i, idx := range indices {
			to[i] = from[idx]
		}
	}
}

// addSelectedElements is the reverse of selectElements: it adds the elements of src to the elements of dst that they were
// selected from. The rows of dst have the given size. It returns false if there is no loop for the type.
func addSelectedElements(typ reflect.Type, dst, src *storage.Header, indices []int, rows, size int) bool {
	switch typ {
	case Int.Type:
		addToRows(dst.Ints(), src.Ints(), indices, rows, size)
	case Int8.Type:
		addToRows(dst.Int8s(), src.Int8s(), indices, rows, size)
	case Int16.Type:
		addToRows(dst.Int16s(), src.Int16s(), indices, rows, size)
	case Int32.Type:
		addToRows(dst.Int32s(), src.Int32s(), indices, rows, size)
	case Int64.Type:
		addToRows(dst.Int64s(), src.Int64s(), indices, rows, size)
	case Uint.Type:
		addToRows(dst.Uints(), src.Uints(), indices, rows, size)
	case Uint8.Type:
		addToRows(dst.Uint8s(), src.Uint8s(), indices, rows, size)
	case Uint16.Type:
		addToRows(dst.Uint16s(), src.Uint16s(), indices, rows, size)
	case Uint32.Type:
		addToRows(dst.Uint32s(), src.Uint32s(), indices, rows, size)
	case Uint64.Type:
		addToRows(dst.Uint64s(), src.Uint64s(), indices, rows, size)
	case Float32.Type:
		addToRows(dst.Float32s(), src.Float32s(), indices, rows, size)
	case Float64.Type:
		addToRows(dst.Float64s(), src.Float64s(), indices, rows, size)
	case Complex64.Type:
		addToRows(dst.Complex64s(), src.Complex64s(), indices, rows, size)
	case Complex128.Type:
		addToRows(dst.Complex128s(), src.Complex128s(), indices, rows, size)
	default:
		return false
	}
	return true
}

func addToRows[T int | int8 | int16 | int32 | int64 | uint | uint8 | uint16 | uint32 | uint64 | float32 | float64 | complex64 | complex128](dst, src []T, indices []int, rows, size int) {
	n := len(indices)
	for r := 0; r < rows; r++ {
		to, from := dst[r*size:(r+1)*size], src[r*n:(r+1)*n]
		for i, idx := range indices {
			to[idx] += from[i]
		}
	}
}
