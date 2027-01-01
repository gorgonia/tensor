package tensor

import (
	"reflect"
	"slices"
	"sort"

	"github.com/pkg/errors"

	"gorgonia.org/tensor/internal/execution"
	"gorgonia.org/tensor/internal/storage"
)

func (e StdEng) Map(fn interface{}, a Tensor, opts ...FuncOpt) (retVal Tensor, err error) {
	if err = unaryCheck(a, nil); err != nil {
		err = errors.Wrap(err, "Failed Map()")
		return
	}

	if m, ok := a.(*CS); ok {
		return sparseUnary(m, false, func(a Tensor, opts ...FuncOpt) (Tensor, error) {
			return e.Map(fn, a, opts...)
		}, opts...)
	}
	// check the type of the function before the reuse tensor is changed
	if err = e.E.Map(a.Dtype().Type, fn, new(storage.Header), false); err != nil {
		return nil, errors.Wrapf(err, "Unable to apply function %T to tensor of %v", fn, a.Dtype())
	}
	a = preserveOperand(a, opts...)

	var reuse DenseTensor
	var safe, incr bool
	if reuse, safe, _, incr, _, err = handleFuncOpts(a.Shape(), a.Dtype(), a.DataOrder(), true, opts...); err != nil {
		return nil, errors.Wrap(err, "Unable to handle funcOpts")
	}
	if incr {
		retVal, err = e.Map(fn, a)
		return e.addToIncr(reuse, retVal, err)
	}
	if maskFn := maskResult(reuse, incr, a); maskFn != nil {
		defer func() { maskFn(retVal, err) }()
	}
	typ := a.Dtype().Type

	// the function is applied to the elements of retVal, in place
	switch {
	case reuse != nil:
		var dataA, dataReuse *storage.Header
		var ait, rit Iterator
		var useIter bool
		if dataA, dataReuse, ait, rit, useIter, err = prepDataUnary(a, reuse); err != nil {
			return nil, errors.Wrapf(err, "StdEng.Map")
		}
		if useIter {
			storage.CopyIter(typ, dataReuse, dataA, rit, ait)
		} else {
			storage.Copy(typ, dataReuse, dataA)
		}
		retVal = reuse
	case !safe:
		retVal = a
	default:
		if v, ok := a.(View); ok && v.IsMaterializable() {
			retVal = v.Materialize()
		} else {
			retVal = a.Clone().(Tensor)
		}
	}

	if retVal.RequiresIterator() {
		err = e.E.MapIter(typ, fn, retVal.hdr(), false, retVal.Iterator())
	} else {
		err = e.E.Map(typ, fn, retVal.hdr(), false)
	}
	if err = handleNoOp(err); err != nil {
		return nil, errors.Wrapf(err, "Unable to apply function %v to tensor of %v", fn, typ)
	}
	return retVal, nil
}

// Reduce applies fn to the elements of a along an axis. Negative axes count from the end. The mask is ignored.
func (e StdEng) Reduce(fn interface{}, a Tensor, axis int, defaultValue interface{}, opts ...FuncOpt) (retVal Tensor, err error) {
	return e.OptimizedReduce(a, axis, fn, fn, fn, defaultValue, opts...)
}

// minReducedRun is the number of contiguous elements from which they are reduced together along the axes that are not the first
// or last one.
const minReducedRun = 8

// OptimizedReduce is like Reduce, but with a function each for the first axis, the last axis, and the axes between them.
func (e StdEng) OptimizedReduce(a Tensor, axis int, firstFn, lastFn, defaultFn, defaultValue interface{}, opts ...FuncOpt) (retVal Tensor, err error) {
	return e.reduceAxis(a, axis, firstFn, lastFn, defaultFn, defaultFn, defaultValue, opts...)
}

// reduceAxis is OptimizedReduce with another function for long runs of contiguous elements along the axes between the first
// and the last one. runFn has to calculate the same as defaultFn, but it can be a function of slices.
func (e StdEng) reduceAxis(a Tensor, axis int, firstFn, lastFn, defaultFn, runFn, defaultValue interface{}, opts ...FuncOpt) (retVal Tensor, err error) {
	if !a.IsNativelyAccessible() {
		return nil, errors.Errorf(inaccessibleData, a)
	}
	if err = unaryCheck(a, nil); err != nil {
		return nil, errors.Wrap(err, "Reduce failed")
	}
	if axis, err = reductionAxis(axis, a.Dims()); err != nil {
		return nil, err
	}

	newShape := make(Shape, 0, a.Dims())
	newShape = append(append(newShape, a.Shape()[:axis]...), a.Shape()[axis+1:]...)
	reuse, safe, _, incr, _, err := handleFuncOpts(newShape, a.Dtype(), DataOrder(0), true, opts...)
	if err != nil {
		return nil, errors.Wrap(err, "Unable to handle funcOpts")
	}
	if !safe {
		return nil, errors.New("Reduce only supports safe operations.")
	}

	if a.Shape().TotalSize() == 0 {
		return e.reduceEmpty(newShape, a.Dtype(), reuse, incr, defaultValue)
	}

	at, err := reductionOperand(a)
	if err != nil {
		return nil, errors.Wrap(err, "Reduce failed")
	}

	// the result is written to a new tensor first if it cannot be written to the reuse tensor directly
	result := reuse
	if reuse == nil || incr || reuse.RequiresIterator() || sharesMemory(at, reuse) {
		result = New(Of(a.Dtype()), WithShape(newShape...), WithEngine(e))
	}

	// actual call out to the internal engine
	typ := a.Dtype().Type
	dataA, dataResult := at.hdr(), result.hdr()
	switch axis {
	case 0:
		size := at.Shape()[0]
		split := at.DataSize() / size
		storage.CopySliced(typ, dataResult, 0, split, dataA, 0, split)
		err = e.E.ReduceFirst(typ, dataA, dataResult, split, size, firstFn)
	case at.Dims() - 1:
		err = e.E.ReduceLast(typ, dataA, dataResult, at.Shape()[axis], defaultValue, lastFn)
	default:
		// without long runs of elements, calling the function for each of them is faster
		inner := ProdInts(at.Shape()[axis+1:])
		if supportsUnaligned && inner >= minReducedRun {
			size := at.Shape()[axis]
			run := inner * int(typ.Size())
			var from, to storage.Header
			for i := 0; i < ProdInts(at.Shape()[:axis]) && err == nil; i++ {
				from.Raw = dataA.Raw[i*size*run : (i+1)*size*run]
				to.Raw = dataResult.Raw[i*run : (i+1)*run]
				err = e.E.ReduceFirst(typ, &from, &to, inner, size, runFn)
			}
			break
		}
		err = e.E.ReduceDefault(typ, dataA, dataResult, at.Shape()[0], at.Shape()[axis], at.Strides()[0], at.Strides()[axis], result.Strides()[0], defaultFn)
	}
	if err != nil {
		return nil, err
	}

	switch {
	case incr:
		return e.Add(reuse, result, UseUnsafe())
	case reuse != nil && result != reuse:
		if _, err = copyDenseIter(reuse, result, nil, nil); err != nil {
			return nil, err
		}
		return reuse, nil
	}
	return result, nil
}

// reduceMasked is reduce for tensors with a mask, whose masked elements are left out. Like in NumPy, an element of the
// result is masked if all the elements that it is calculated from are masked. axes has to be sorted.
func (e StdEng) reduceMasked(op string, methods func(t reflect.Type) (interface{}, interface{}, interface{}, error), a *Dense, axes []int) (Tensor, error) {
	mask := append([]bool(nil), rowMajorMask(a)...)
	d, err := rowMajorCopy(a) // the elements under the mask are changed
	if err != nil {
		return nil, err
	}
	t := d.(*Dense)
	firstFn, lastFn, defaultFn, err := methods(a.t.Type)
	if err != nil {
		return nil, err
	}
	zero := reflect.Zero(a.t.Type).Interface()

	if len(axes) == 0 || len(axes) == a.Dims() {
		if err := t.Reshape(t.len()); err != nil {
			return nil, err
		}
		axes = []int{0}
	}
	for i, axis := range axes {
		axis -= i // the axes before it are not there anymore
		mask = replaceMasked(t, mask, axis, op == "Sum")
		reduced, err := e.reduceAxis(t, axis, firstFn, lastFn, defaultFn, firstFn, zero)
		if err != nil {
			return nil, err
		}
		t = reduced.(*Dense)
	}

	for _, masked := range mask {
		if masked {
			t.mask = mask
			break
		}
	}
	return t, nil
}

// replaceMasked replaces the masked elements of t by elements that do not change the result of a reduction along an axis:
// zeros for a sum, and another element along the axis for a maximum or a minimum. t and its mask have to be in row major
// order. It returns the mask of the result.
func replaceMasked(t *Dense, mask []bool, axis int, isSum bool) []bool {
	shape := t.Shape()
	size := shape[axis]
	outer, inner := Shape(shape[:axis]).TotalSize(), Shape(shape[axis+1:]).TotalSize()
	zero := reflect.Zero(t.t.Type).Interface()

	retVal := make([]bool, 0, outer*inner)
	for o := 0; o < outer; o++ {
		for i := 0; i < inner; i++ {
			start := o*size*inner + i
			valid := -1 // the first element that is not masked
			for k := 0; k < size && valid < 0; k++ {
				if at := start + k*inner; !mask[at] {
					valid = at
				}
			}
			retVal = append(retVal, valid < 0)

			replacement := zero
			if !isSum && valid >= 0 {
				replacement = t.Get(valid)
			}
			for k := 0; k < size; k++ {
				if at := start + k*inner; mask[at] {
					t.Set(at, replacement)
				}
			}
		}
	}
	return retVal
}

func containsInt(a []int, x int) bool {
	for _, v := range a {
		if v == x {
			return true
		}
	}
	return false
}

// reduceEmpty returns the result of reducing a tensor without elements, which has the default value everywhere.
func (e StdEng) reduceEmpty(shape Shape, dt Dtype, reuse DenseTensor, incr bool, defaultValue interface{}) (Tensor, error) {
	result := New(Of(dt), WithShape(shape...), WithEngine(e))
	if shape.TotalSize() > 0 {
		if err := result.Memset(defaultValue); err != nil {
			return nil, err
		}
	}
	switch {
	case reuse == nil:
		return result, nil
	case shape.TotalSize() == 0:
		return reuse, nil
	case incr:
		return e.Add(reuse, result, UseUnsafe())
	}
	_, err := copyDenseIter(reuse, result, nil, nil)
	return reuse, err
}

// reductionAxis returns the axis of a tensor with a number of dimensions. Like in PyTorch, negative axes count from the end.
func reductionAxis(axis, dims int) (int, error) {
	if axis < -dims || axis >= dims {
		return 0, errors.Errorf(invalidAxis, axis, dims)
	}
	if axis < 0 {
		axis += dims
	}
	return axis, nil
}

// reductionOperand returns a tensor with the elements of a in row major order and without gaps between them. That is a
// itself if possible, and a copy otherwise.
func reductionOperand(a Tensor) (DenseTensor, error) {
	at, err := getDenseTensor(a)
	if err != nil {
		return nil, err
	}
	// the loops use the strides of all axes, even of those with one element, which can have any stride
	if at.DataOrder().IsRowMajor() && !at.RequiresIterator() && slices.Equal(at.Strides(), at.Shape().CalcStrides()) {
		return at, nil
	}
	return rowMajorScratch(at)
}

func (e StdEng) Sum(a Tensor, along ...int) (retVal Tensor, err error) {
	a2 := a
	if v, ok := a.(View); ok && v.IsMaterializable() {
		a2 = v.Materialize()
	}
	return e.reduce("Sum", execution.MonotonicSum, execution.SumMethods, a2, along...)
}

func (e StdEng) Min(a Tensor, along ...int) (retVal Tensor, err error) {
	a2 := a
	if v, ok := a.(View); ok && v.IsMaterializable() {
		a2 = v.Materialize()
	}
	return e.reduce("Min", execution.MonotonicMin, execution.MinMethods, a2, along...)
}

func (e StdEng) Max(a Tensor, along ...int) (retVal Tensor, err error) {
	a2 := a
	if v, ok := a.(View); ok && v.IsMaterializable() {
		a2 = v.Materialize()
	}
	return e.reduce("Max", execution.MonotonicMax, execution.MaxMethods, a2, along...)
}

func (e StdEng) reduce(
	op string,
	monotonicMethod func(t reflect.Type, a *storage.Header) (interface{}, error),
	methods func(t reflect.Type) (interface{}, interface{}, interface{}, error),
	a Tensor,
	along ...int) (retVal Tensor, err error) {
	switch at := a.(type) {
	case *Dense:
		hdr := at.hdr()
		typ := at.t.Type

		// the axes are copied, because they belong to the caller
		axes := make([]int, len(along))
		for i, axis := range along {
			if axes[i], err = reductionAxis(axis, a.Dims()); err != nil {
				return nil, err
			}
		}
		sort.Ints(axes)
		for i := 1; i < len(axes); i++ {
			if axes[i] == axes[i-1] {
				return nil, errors.Errorf("cannot perform %s with repeated axis %d", op, axes[i])
			}
		}

		// like in PyTorch, the sum of no elements is 0, but they have no maximum or minimum
		if op != "Sum" {
			for i, dim := range a.Shape() {
				if dim == 0 && (len(axes) == 0 || containsInt(axes, i)) {
					return nil, errors.Errorf("%s needs at least one element along axis %d of a tensor with shape %v", op, i, a.Shape())
				}
			}
		}

		if at.IsMasked() && at.len() > 0 {
			return e.reduceMasked(op, methods, at, axes)
		}

		// without repeated axes, this means that all the axes are accounted for, so it returns a scalar value
		if len(axes) == a.Dims() || len(axes) == 0 {
			var ret interface{}
			if ret, err = monotonicMethod(typ, hdr); err != nil {
				return
			}
			return New(FromScalar(ret), WithEngine(e)), nil
		}
		var firstFn, lastFn, defaultFn interface{}
		if firstFn, lastFn, defaultFn, err = methods(typ); err != nil {
			return
		}
		defaultVal := reflect.Zero(typ).Interface()

		retVal = a
		for i, axis := range axes {
			axis -= i // the axes before it are not there anymore
			if retVal, err = e.reduceAxis(retVal, axis, firstFn, lastFn, defaultFn, firstFn, defaultVal); err != nil {
				return
			}
		}
		return

	default:
		return nil, errors.Errorf("Cannot perform %s on %T", op, a)
	}

}
